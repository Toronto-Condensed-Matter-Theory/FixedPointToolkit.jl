module FPoint

    export FixedPoint!, ContinueFixedPoint!, Residuals, Jacobian, Stability

    using ..FixedPointToolkit.SelfConsistency: SelfCons
    using ..FixedPointToolkit.Updates: max_residual
    using ..FixedPointToolkit.Checkpointer: save_checkpoint, read_checkpoint, ReCreateSelfCons

    using Logging, LinearAlgebra, Random
    using KrylovKit: eigsolve


    ##  Stall handling of FixedPoint! (stall_window > 0). A stall (no drop by `drop` within `window` iterations) clears the
    ##  Update's history (`fresh`): history from far away steers Anderson near a fixed point. With the escape on, the
    ##  rightmost eigenvalue of the map's Jacobian, off the caller's `null` directions, is computed at convergence and at a
    ##  second stall in a row. Above 1 + SADDLE_TOL the next input follows its eigenvector out of the saddle (follow_mode),
    ##  the sign flipped and the first step doubled on each return to the same saddle, at most MAX_KICKS times. Simple
    ##  mixing then takes over (the descent): it grows every unstable mode by 1 + alpha (λ - 1) per step and so moves away
    ##  from saddles, where Anderson and Broyden, restarted next to one, converge back onto it. The descent ends when the
    ##  residual has changed by the factor `drop` (growth: a mode below 1 - 2 / alpha, which simple mixing cannot take)
    ##  or after `window` steps.
    const HISTORY_KEYS = (:X, :G, :B)       ##  Anderson X, G; Broyden B
    const SADDLE_TOL, KICK0, MAX_KICKS, MAX_STEP = 1e-3, 1e-2, 4, 7
    mutable struct Stall
        window::Int64; drop::Float64; escape::Bool; null::Any; fresh::Dict{Symbol, Any}
        w0::Int64; r0::Float64; rmin::Float64; stalls::Int64; escapes::Int64
        saddle::Any; kicks::Int64; kick::Any; lambda::Float64; alpha::Float64; descent::Int64; rd::Float64
    end
    Stall(SC::SelfCons, window, drop, escape, null) = Stall(window, drop, escape, null,
        Dict{Symbol, Any}(k => v for (k, v) in SC.Update_kwargs if !(k in HISTORY_KEYS)), 0,
        Float64(max_residual(SC.VIns[end], SC.VOuts[end])), Inf, 0, 0, nothing, 0, nothing, NaN,
        Float64(get(SC.Update_kwargs, :alpha, 0.5)), 0, Inf)

    ##  x as the real vector [Re x; Im x] (a map that depends on conj(x) is only R-linear), and back in the shape of x
    realvec(x) = eltype(x) <: Complex ? vcat(real(vec([x;])), imag(vec([x;]))) : Float64.(vec([x;]))
    function fromreal(r, x)
        n   =   length(x)
        v   =   eltype(x) <: Complex ? complex.(r[1:n], r[n+1:end]) : r
        return x isa Number ? v[1] : v
    end

    ##  Orthonormal real basis of the span of the columns of null(x) (each in the shape of x); directions below SADDLE_TOL
    ##  of the largest are dropped
    function null_basis(null, x)
        n   =   length(realvec(x))
        null === nothing && return zeros(n, 0)
        N   =   null(x)
        size(N, 2) == 0 && return zeros(n, 0)
        F   =   svd(reduce(hcat, [realvec(c) for c in eachcol(N)]))
        return F.U[:, F.S .> SADDLE_TOL * F.S[1]]
    end

    ##  Rightmost eigenvalue and real unit eigenvector (as x, max-norm 1) of the Jacobian of x -> F(x, F_args...; F_kwargs...)
    ##  at x, F(x) = fx given, on the complement of the orthonormal columns of Y (exact eigenvalue-1 directions: the
    ##  Jacobian is block-triangular there, so the rest of its spectrum is kept). Arnoldi on forward-difference products
    ##  from a fixed random vector, so that modes of every symmetry are reached.
    function rightmost_mode(F, F_args, F_kwargs, x, fx, Y; h = 1e-6)
        r0, f0  =   realvec(x), realvec(fx)
        off(d)  =   d .- Y * (Y' * d)
        Jv(d)   =   off((realvec(F(fromreal(r0 .+ h .* off(d), x), F_args... ; F_kwargs...)) .- f0) ./ h)
        vals, vecs, info    =   eigsolve(Jv, off(randn(Xoshiro(1), length(r0))), 1, :LR; krylovdim = min(30, length(r0) - size(Y, 2)),
                                         tol = SADDLE_TOL / 4, maxiter = 10)
        info.converged >= 1 || @warn "Jacobian eigensolve not converged (residual $(info.normres[1])): the stability check is approximate."
        u   =   real.(vecs[1])
        return real(vals[1]), fromreal(u ./ norm(u, Inf), x)
    end

    ##  Out of the saddle x (F(x) = fx) along its unstable mode u: steps KICK0 scale 2^k, k = k0, ..., MAX_STEP, until the
    ##  residual along u stops growing (past the inflection, where the slope of the map along u falls below 1). Anderson
    ##  restarted short of it solves its way back onto the saddle; beyond it, towards the next minimum. Returns that
    ##  (input, output).
    function follow_mode(SC::SelfCons, x, fx, u, scale, k0)
        ur      =   realvec(u)
        along(y, fy)    =   dot(ur, realvec(fy) .- realvec(y))
        y, fy   =   x, fx
        p       =   along(x, fx)
        for k in min(k0, MAX_STEP):MAX_STEP
            y   =   x .+ (KICK0 * scale * 2.0^k) .* u
            fy  =   SC.F(y, SC.F_args... ; SC.F_kwargs...)
            q   =   along(y, fy)
            q <= p && break
            p   =   q
        end
        return y, fy
    end

    ##  After each iteration: the stall bookkeeping, and with the escape the stability check. Sets s.kick to the next
    ##  (input, output) when the current input sits at a saddle.
    function stall!(s::Stall, SC::SelfCons, iter::Int64, Delta::Real, tol::Real)
        s.window > 0 || return
        if s.descent > 0                    ##  the stall window starts when the Update resumes
            s.descent   =   (Delta < s.rd / s.drop || Delta > s.rd * s.drop) ? 0 : s.descent - 1
            s.w0, s.r0, s.rmin  =   iter, Delta, Inf
            Delta < tol || return
            s.descent   =   0
        end
        s.rmin  =   min(s.rmin, Delta)
        full    =   iter - s.w0 >= s.window
        stalled =   full && s.rmin > s.r0 / s.drop
        if !(Delta < tol || stalled)
            full && ((s.w0, s.r0, s.rmin) = (iter, Delta, Inf))
            return
        end
        s.w0, s.r0, s.rmin  =   iter, Delta, Inf
        s.stalls    =   stalled ? s.stalls + 1 : 0
        clear!()    =   (SC.Update_kwargs = copy(s.fresh))
        if !s.escape || s.stalls == 1
            stalled && clear!()
            stalled && @info "Stalled near residual $(Delta) for $(s.window) iterations: Update history cleared."
            return
        end
        s.stalls    =   0
        x, fx       =   SC.VIns[end], SC.VOuts[end]
        s.lambda, u =   rightmost_mode(SC.F, SC.F_args, SC.F_kwargs, x, fx, null_basis(s.null, x))
        if s.lambda > 1 + SADDLE_TOL
            scale   =   max(norm(x, Inf), 1.0)
            same    =   s.saddle !== nothing && norm(x .- s.saddle, Inf) < KICK0 * scale
            s.kicks =   same ? s.kicks + 1 : 0
            same || (s.saddle = x)
            if s.kicks < MAX_KICKS
                s.kick      =   follow_mode(SC, x, fx, (-1)^s.kicks .* u, scale, s.kicks)
                s.escapes   +=  1
                @info "Saddle (Jacobian eigenvalue $(s.lambda)) at residual $(Delta): following its mode out."
                return
            end
        end
        stalled && clear!()
    end

    ##  One iteration of FixedPoint!: the Update's step, the step off a saddle (the Update's history cleared), or a
    ##  simple-mixing step of the descent that follows it
    function step!(SC::SelfCons, s::Stall, SelfConsParams)
        if s.kick !== nothing
            (x, y), s.kick  =   s.kick, nothing
            SC.Update_kwargs    =   copy(s.fresh)
            updates =   Dict{String, Any}("VInNext" => x, "VOutNext" => y, "Delta" => max_residual(x, y))
            s.descent, s.rd     =   s.window, updates["Delta"]
        elseif s.descent > 0
            x       =   SC.VIns[end] .+ s.alpha .* (SC.VOuts[end] .- SC.VIns[end])
            y       =   SC.F(x, SC.F_args... ; SC.F_kwargs...)
            updates =   Dict{String, Any}("VInNext" => x, "VOutNext" => y, "Delta" => max_residual(x, y))
        else
            updates =   SC.Update(SC.VIns[end], SC.VOuts[end], SC.F ; F_args = SC.F_args, F_kwargs = SC.F_kwargs, SC.Update_kwargs..., SelfConsParams...)
            SC.Update_kwargs    =   get(updates, "kwargs", SC.Update_kwargs)
            SC.F_args           =   get(updates, "F_args", SC.F_args)
            SC.F_kwargs         =   get(updates, "F_kwargs", SC.F_kwargs)
        end
        push!(SC.VIns, updates["VInNext"])
        push!(SC.VOuts, updates["VOutNext"])
        return updates["Delta"]
    end


@doc """
```julia
FixedPoint!(SC::SelfCons; tol::Float64=1e-6, max_iter::Int64=100, stall_window::Int64=0, stall_drop::Float64=10.0, escape::Bool=true, null_directions=nothing) --> NamedTuple
FixedPoint!(SC::SelfCons, fileName::String; tol::Float64=1e-6, max_iter::Int64=100, checkpoint_interval::Int64 = 10, <same stall options>) --> NamedTuple
```

Runs a fixed point iteration on the `SelfCons` SC with a convergence tolerance of `tol` per input, and a maximum iteration cutoff of `max_iter`.
Optionally can also pass a `fileName` to checkpoint and save the results in. Can pass a kwarg `checkpoint_interval` to set the checkpoint frequency.
Returns `(converged, iterations, residual, escapes, lambda)` of this call, kept as `SC.Status`.

**Stalls** (`stall_window > 0`; off by default). When `stall_window` iterations pass without a drop of the residual by
`stall_drop`, `SC.Update` restarts with an empty history (the keys `:X`, `:G`, `:B` dropped from `SC.Update_kwargs`):
a history gathered far from the fixed point steers Anderson and Broyden wrong near it.

**Saddle escape** (`stall_window > 0` and `escape = true`). Accelerated updates (Anderson, Broyden) solve `F(x) = x` and
converge to unstable fixed points as readily as to stable ones. With the escape on, the rightmost eigenvalue `λ` of the
Jacobian of `F` is computed (Arnoldi on forward differences, a few dozen evaluations of `F`) at convergence and at a second
stall in a row. If `Re λ > 1.001`, the next input follows its eigenvector out of the saddle, in steps of 1e-2 max(|x|, 1) 2^k,
k = 0, ..., 7, until the residual along it stops growing (the sign flipped and the first step doubled on each return
to the same saddle, at most 4 times). Simple mixing with the Update's `alpha` (default 0.5) follows until the residual has
changed by the factor `stall_drop` either way, or for `stall_window` steps: it moves away from saddles, which an accelerated
update restarted next to one converges back onto. `SC.Update` then restarts with an empty history. `lambda` is the last eigenvalue found
(NaN if none was computed): at a converged result, `lambda <= 1.001` certifies a stable fixed point. Steps count towards
`max_iter`. With `escape = false` stalls only restart the history and no eigenvalue is computed.

`null_directions(x)` (optional) returns a matrix whose columns, in the shape of `x`, span directions of eigenvalue exactly 1
at every fixed point, such as the infinitesimal rotations of `x` by a continuous symmetry of `F` (Goldstone modes). The
eigenvalue is then computed off them: a cluster at 1 otherwise slows the Arnoldi and can hide a weak saddle, and `lambda` of
a stable result is its rightmost eigenvalue that is not a symmetry rotation.

"""
    function FixedPoint!(SC::SelfCons; tol::Float64=1e-6, max_iter::Int64=100, stall_window::Int64=0, stall_drop::Float64=10.0,
                         escape::Bool=true, null_directions=nothing)

        SelfConsParams  =   Dict(:iter => 0, :max_iter => max_iter)
        stall           =   Stall(SC, stall_window, stall_drop, escape, null_directions)
        Delta           =   stall.r0

        @info "Beginning Iterations..."
        for iter in 1:max_iter

            SelfConsParams[:iter]  =   SelfConsParams[:iter] + 1
            Delta   =   step!(SC, stall, SelfConsParams)
            stall!(stall, SC, iter, Delta, tol)

            if Delta < tol && stall.kick === nothing
                @info "Converged within tolerance = $(tol)"
                break
            end

        end

        return SC.Status = (converged = Delta < tol, iterations = SelfConsParams[:iter], residual = Float64(Delta), escapes = stall.escapes, lambda = stall.lambda)
    end

    function FixedPoint!(SC::SelfCons, fileName::String; tol::Float64=1e-6, max_iter::Int64=100, checkpoint_interval::Int64 = 10,
                         stall_window::Int64=0, stall_drop::Float64=10.0, escape::Bool=true, null_directions=nothing, _extra...)

        SelfConsParams  =   Dict(:iter => 0, :max_iter => max_iter, :tol => tol, :checkpoint_interval => checkpoint_interval)
        stall           =   Stall(SC, stall_window, stall_drop, escape, null_directions)
        Delta           =   stall.r0

        @info "Beginning Iterations..."
        for iter in 1:max_iter

            SelfConsParams[:iter]  =   SelfConsParams[:iter] + 1
            Delta   =   step!(SC, stall, SelfConsParams)
            stall!(stall, SC, iter, Delta, tol)

            if iter == 1 || (iter % checkpoint_interval) == 0 || iter == max_iter
                save_checkpoint(fileName, SC, SelfConsParams)
                @info "Checkpoint Saved in $(fileName)."
            end

            if Delta < tol && stall.kick === nothing
                @info "Converged within tolerance = $(tol)"

                save_checkpoint(fileName, SC, SelfConsParams)
                @info "Result Saved in $(fileName)."

                break
            end

        end

        return SC.Status = (converged = Delta < tol, iterations = SelfConsParams[:iter], residual = Float64(Delta), escapes = stall.escapes, lambda = stall.lambda)
    end


@doc """
```julia
Residuals(SC::SelfCons) --> Vector{Float64}
```

The largest per-component |VOut - VIn| of every (input, output) pair of `SC`, the initial guess first.

"""
    Residuals(SC::SelfCons) = [Float64(max_residual(i, o)) for (i, o) in zip(SC.VIns, SC.VOuts)]


@doc """
```julia
Jacobian(F::Function, x::AbstractVector; F_args::Tuple = (), F_kwargs::Dict = Dict(), h::Float64 = 1e-6) --> Matrix{Float64}
```

Forward-difference Jacobian of the map `x -> F(x, F_args...; F_kwargs...)` at `x`, one evaluation of `F` per real dimension.
Complex `x` is taken as the real vector `[Re x; Im x]` (a map that depends on `conj(x)` is only R-linear), so the matrix is
`2n x 2n`. At a fixed point, eigenvalues `λ` with `|λ| > 1` are unstable directions of the plain iteration, simple mixing
with step `alpha` scales each mode by `1 - alpha (1 - λ)`, and eigenvalues at 1 are symmetry (Goldstone) directions.

"""
    function Jacobian(F::Function, x::AbstractVector; F_args::Tuple = (), F_kwargs::Dict = Dict(), h::Float64 = 1e-6) :: Matrix{Float64}
        r0      =   realvec(x)
        f0      =   realvec(F(fromreal(r0, x), F_args... ; F_kwargs...))
        J       =   zeros(length(r0), length(r0))
        for j in eachindex(r0)
            r       =   copy(r0)
            r[j]    +=  h
            J[:, j] =   (realvec(F(fromreal(r, x), F_args... ; F_kwargs...)) .- f0) ./ h
        end
        return J
    end


@doc """
```julia
Stability(F::Function, x::AbstractVector; F_args::Tuple = (), F_kwargs::Dict = Dict(), null_directions = nothing) --> Float64
```

The rightmost eigenvalue of the Jacobian of `x -> F(x, F_args...; F_kwargs...)` at a fixed point `x`, off the directions
`null_directions(x)` (as in [`FixedPoint!`](@ref)): the check the saddle escape runs, without the escape. Above 1.001, `x`
is a saddle.

"""
    function Stability(F::Function, x::AbstractVector; F_args::Tuple = (), F_kwargs::Dict = Dict(), null_directions = nothing) :: Float64
        return rightmost_mode(F, F_args, F_kwargs, x, F(x, F_args... ; F_kwargs...), null_basis(null_directions, x))[1]
    end


@doc """
```julia
ContinueFixedPoint!(fileName::String, F::T, Update::R) where {T<:Function, R<:Function}
```

Reruns a fixed point iteration on the `SelfCons` reconstructed from the checkpoint saved in the JLD2 file `fileName`.

"""
    function ContinueFixedPoint!(fileName::String, F::T, Update::R) where {T<:Function, R<:Function}

        checkpoint      =   read_checkpoint(fileName)
        SelfConsParams  =   checkpoint["Self-consistency params"]
        SC              =   ReCreateSelfCons(checkpoint, F, Update)

        @info "Resuming..."
        FixedPoint!(SC, fileName; SelfConsParams...)

        return SC
    end

    function ContinueFixedPoint!(fileName::String, F::T, Update::R, SelfConsParams::Dict{Symbol, Real}) where {T<:Function, R<:Function}

        checkpoint      =   read_checkpoint(fileName)
        SC              =   ReCreateSelfCons(checkpoint, F, Update)

        @info "Resuming ..."
        FixedPoint!(SC, fileName; SelfConsParams...)

        return SC
    end








end