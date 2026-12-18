module FPoint

    export FixedPoint!, ContinueFixedPoint!, Residuals, Jacobian

    using ..FixedPointToolkit.SelfConsistency: SelfCons
    using ..FixedPointToolkit.Updates: max_residual
    using ..FixedPointToolkit.Checkpointer: save_checkpoint, read_checkpoint, ReCreateSelfCons

    using Logging, LinearAlgebra, Random
    using KrylovKit: eigsolve


    ##  Saddle escape of FixedPoint! (stall_window > 0). Checked at convergence and at every stall (no drop by `drop` within
    ##  `window` iterations): the rightmost eigenvalue of the map's Jacobian at the current input. Above 1 + SADDLE_TOL the
    ##  next input is a step along its eigenvector, of KICK0 x max(|x|, 1), x4 and sign flipped each time the solve
    ##  returns to the same saddle, at most MAX_KICKS times; the Update then restarts with an empty history (`fresh`).
    const HISTORY_KEYS = (:X, :G, :B)       ##  Anderson X, G; Broyden B
    const SADDLE_TOL, KICK0, MAX_KICKS = 1e-3, 1e-2, 4
    mutable struct Stall
        window::Int64; drop::Float64; fresh::Dict{Symbol, Any}
        w0::Int64; r0::Float64; rmin::Float64; escapes::Int64
        saddle::Any; kicks::Int64; kick::Any; lambda::Float64
    end
    Stall(SC::SelfCons, window, drop) = Stall(window, drop,
        Dict{Symbol, Any}(k => v for (k, v) in SC.Update_kwargs if !(k in HISTORY_KEYS)), 0,
        Float64(max_residual(SC.VIns[end], SC.VOuts[end])), Inf, 0, nothing, 0, nothing, NaN)

    ##  x as the real vector [Re x; Im x] (a map that depends on conj(x) is only R-linear), and back in the shape of x
    realvec(x) = eltype(x) <: Complex ? vcat(real(vec([x;])), imag(vec([x;]))) : Float64.(vec([x;]))
    function fromreal(r, x)
        n   =   length(x)
        v   =   eltype(x) <: Complex ? complex.(r[1:n], r[n+1:end]) : r
        return x isa Number ? v[1] : v
    end

    ##  Rightmost eigenvalue and real unit eigenvector (as x) of the Jacobian of F at x, F(x) = fx given: Arnoldi on
    ##  forward-difference products, from a fixed random vector so that modes of every symmetry are reached.
    function rightmost_mode(SC::SelfCons, x, fx; h = 1e-6)
        r0, f0  =   realvec(x), realvec(fx)
        Jv(d)   =   (realvec(SC.F(fromreal(r0 .+ h .* d, x), SC.F_args... ; SC.F_kwargs...)) .- f0) ./ h
        vals, vecs, info    =   eigsolve(Jv, randn(Xoshiro(1), length(r0)), 1, :LR; krylovdim = min(30, length(r0)), tol = 1e-4, maxiter = 10)
        info.converged >= 1 || @warn "Jacobian eigensolve not converged (residual $(info.normres[1])): the stability check is approximate."
        u   =   real.(vecs[1])
        return real(vals[1]), fromreal(u ./ norm(u, Inf), x)
    end

    ##  After each iteration: the stall bookkeeping, and at convergence or a stall the stability check. Sets s.kick to
    ##  the next input when the current one sits at a saddle; a stall without one only restarts the Update's history.
    function stall!(s::Stall, SC::SelfCons, iter::Int64, Delta::Real, tol::Real)
        s.window > 0 || return
        s.rmin  =   min(s.rmin, Delta)
        full    =   iter - s.w0 >= s.window
        stalled =   full && s.rmin > s.r0 / s.drop
        if !(Delta < tol || stalled)
            full && ((s.w0, s.r0, s.rmin) = (iter, Delta, Inf))
            return
        end
        x       =   SC.VIns[end]
        s.lambda, u =   rightmost_mode(SC, x, SC.VOuts[end])
        s.w0, s.r0, s.rmin  =   iter, Delta, Inf
        if s.lambda > 1 + SADDLE_TOL
            scale   =   max(norm(x, Inf), 1.0)
            same    =   s.saddle !== nothing && norm(x .- s.saddle, Inf) < KICK0 * scale
            s.kicks =   same ? s.kicks + 1 : 0
            same || (s.saddle = x)
            s.kicks < MAX_KICKS || return
            s.kick      =   x .+ (KICK0 * (-4)^s.kicks * scale) .* u
            s.escapes   +=  1
            @info "Saddle (Jacobian eigenvalue $(s.lambda)) at residual $(Delta): stepping along its mode."
        elseif stalled
            SC.Update_kwargs    =   copy(s.fresh)
            @info "Stalled near residual $(Delta) for $(s.window) iterations at a stable point (eigenvalue $(s.lambda)): Update history cleared."
        end
    end

    ##  One iteration of FixedPoint!: the Update's step, or the step off a saddle with a fresh Update history
    function step!(SC::SelfCons, s::Stall, SelfConsParams)
        if s.kick !== nothing
            x, s.kick   =   s.kick, nothing
            SC.Update_kwargs    =   copy(s.fresh)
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
FixedPoint!(SC::SelfCons; tol::Float64=1e-6, max_iter::Int64=100, stall_window::Int64=0, stall_drop::Float64=10.0) --> NamedTuple
FixedPoint!(SC::SelfCons, fileName::String; tol::Float64=1e-6, max_iter::Int64=100, checkpoint_interval::Int64 = 10, <same stall options>) --> NamedTuple
```

Runs a fixed point iteration on the `SelfCons` SC with a convergence tolerance of `tol` per input, and a maximum iteration cutoff of `max_iter`.
Optionally can also pass a `fileName` to checkpoint and save the results in. Can pass a kwarg `checkpoint_interval` to set the checkpoint frequency.
Returns `(converged, iterations, residual, escapes, lambda)` of this call.

**Saddle escape** (`stall_window > 0`; off by default). Accelerated updates (Anderson, Broyden) solve `F(x) = x` and converge
to unstable fixed points as readily as to stable ones, or hold the iteration near one without converging. With the escape on,
the rightmost eigenvalue `λ` of the Jacobian of `F` is computed (Arnoldi on forward differences, a few dozen evaluations of `F`)
at convergence and whenever `stall_window` iterations pass without a drop of the residual by `stall_drop`. If `Re λ > 1.001`,
the next input steps along its eigenvector (1e-2 max(|x|, 1), four times larger with the sign flipped on each return to the
same saddle, at most 4 steps) and `SC.Update` restarts with an empty history (the keys `:X`, `:G`, `:B` dropped from
`SC.Update_kwargs`). A stall at a stable point only restarts the history. `lambda` is the last eigenvalue found (NaN if none
was computed): at a converged result, `lambda <= 1.001` certifies a stable fixed point. Steps count towards `max_iter`.

"""
    function FixedPoint!(SC::SelfCons; tol::Float64=1e-6, max_iter::Int64=100, stall_window::Int64=0, stall_drop::Float64=10.0)

        SelfConsParams  =   Dict(:iter => 0, :max_iter => max_iter)
        stall           =   Stall(SC, stall_window, stall_drop)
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

        return (converged = Delta < tol, iterations = SelfConsParams[:iter], residual = Float64(Delta), escapes = stall.escapes, lambda = stall.lambda)
    end

    function FixedPoint!(SC::SelfCons, fileName::String; tol::Float64=1e-6, max_iter::Int64=100, checkpoint_interval::Int64 = 10,
                         stall_window::Int64=0, stall_drop::Float64=10.0, _extra...)

        SelfConsParams  =   Dict(:iter => 0, :max_iter => max_iter, :tol => tol, :checkpoint_interval => checkpoint_interval)
        stall           =   Stall(SC, stall_window, stall_drop)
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

        return (converged = Delta < tol, iterations = SelfConsParams[:iter], residual = Float64(Delta), escapes = stall.escapes, lambda = stall.lambda)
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