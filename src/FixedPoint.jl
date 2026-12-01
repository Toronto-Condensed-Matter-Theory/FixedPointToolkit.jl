module FPoint

    export FixedPoint!, ContinueFixedPoint!, Residuals, Jacobian

    using ..FixedPointToolkit.SelfConsistency: SelfCons
    using ..FixedPointToolkit.Updates: SimpleMixing, max_residual
    using ..FixedPointToolkit.Checkpointer: save_checkpoint, read_checkpoint, ReCreateSelfCons

    using Logging


    ##  Saddle-escape bookkeeping of FixedPoint!: the current stall window (first iteration w0, residual r0 there, smallest
    ##  residual since), the simple-mixing iterations left, and SC.Update_kwargs without the history, restored after an escape.
    const HISTORY_KEYS = (:X, :G, :B)       ##  Anderson X, G; Broyden B
    mutable struct Stall
        window::Int64; drop::Float64; iters::Int64; alpha::Float64; fresh::Dict{Symbol, Any}
        w0::Int64; r0::Float64; rmin::Float64; left::Int64; escapes::Int64
    end
    Stall(SC::SelfCons, window, drop, iters, alpha) = Stall(window, drop, iters, alpha,
        Dict{Symbol, Any}(k => v for (k, v) in SC.Update_kwargs if !(k in HISTORY_KEYS)), 0, Float64(max_residual(SC.VIns[end], SC.VOuts[end])), Inf, 0, 0)

    function stall!(s::Stall, SC::SelfCons, iter::Int64, Delta::Real)
        if s.left > 0
            s.left  -=  1
            s.left == 0 && (SC.Update_kwargs = copy(s.fresh); (s.w0, s.r0, s.rmin) = (iter, Delta, Inf))
        elseif s.window > 0
            s.rmin  =   min(s.rmin, Delta)
            if iter - s.w0 >= s.window
                if s.rmin > s.r0 / s.drop
                    s.left, s.escapes   =   s.iters, s.escapes + 1
                    @info "Stalled near residual $(s.rmin) for $(s.window) iterations: $(s.iters) iterations of simple mixing (alpha = $(s.alpha))."
                end
                s.w0, s.r0, s.rmin  =   iter, Delta, Inf
            end
        end
    end


@doc """
```julia
FixedPoint!(SC::SelfCons; tol::Float64=1e-6, max_iter::Int64=100, stall_window::Int64=0, stall_drop::Float64=10.0, escape_iters::Int64=300, escape_alpha::Float64=alpha of SC) --> NamedTuple
FixedPoint!(SC::SelfCons, fileName::String; tol::Float64=1e-6, max_iter::Int64=100, checkpoint_interval::Int64 = 10, <same stall options>) --> NamedTuple
```

Runs a fixed point iteration on the `SelfCons` SC with a convergence tolerance of `tol` per input, and a maximum iteration cutoff of `max_iter`.
Optionally can also pass a `fileName` to checkpoint and save the results in. Can pass a kwarg `checkpoint_interval` to set the checkpoint frequency.
Returns `(converged, iterations, residual, escapes)` of this call.

**Saddle escape** (`stall_window > 0`; off by default). Accelerated updates (Anderson, Broyden) solve `F(x) = x` and converge
to unstable fixed points as readily as to stable ones; near one whose Jacobian has eigenvalues above 1 they can also hold
the iteration without converging. Every `stall_window` iterations the smallest residual of the window is compared with
the residual at its start. Without a drop by `stall_drop`, `escape_iters` iterations of simple mixing with step
`escape_alpha` follow. Simple mixing converges only to fixed points that are stable under it and grows an unstable mode
`λ > 1` by `1 + escape_alpha (λ - 1)` per iteration, so the iteration leaves the saddle. `SC.Update` then restarts with an
empty history (the keys `:X`, `:G`, `:B` dropped from `SC.Update_kwargs`). All iterations count towards `max_iter`.

"""
    function FixedPoint!(SC::SelfCons; tol::Float64=1e-6, max_iter::Int64=100, stall_window::Int64=0, stall_drop::Float64=10.0,
                         escape_iters::Int64=300, escape_alpha::Float64=Float64(get(SC.Update_kwargs, :alpha, 0.5)))

        SelfConsParams  =   Dict(:iter => 0, :max_iter => max_iter)
        stall           =   Stall(SC, stall_window, stall_drop, escape_iters, escape_alpha)
        Delta           =   stall.r0

        @info "Beginning Iterations..."
        for iter in 1:max_iter

            SelfConsParams[:iter]  =   SelfConsParams[:iter] + 1

            escaping    =   stall.left > 0      ##  simple mixing, its kwargs not kept
            updates =   escaping ? SimpleMixing(SC.VIns[end], SC.VOuts[end], SC.F ; F_args = SC.F_args, F_kwargs = SC.F_kwargs, alpha = stall.alpha) :
                                   SC.Update(SC.VIns[end], SC.VOuts[end], SC.F ; F_args = SC.F_args, F_kwargs = SC.F_kwargs, SC.Update_kwargs..., SelfConsParams...)

            escaping || (SC.Update_kwargs  =   get(updates, "kwargs", SC.Update_kwargs))
            SC.F_args         =   get(updates, "F_args", SC.F_args)
            SC.F_kwargs       =   get(updates, "F_kwargs", SC.F_kwargs)

            push!(SC.VIns, updates["VInNext"])
            push!(SC.VOuts, updates["VOutNext"])

            Delta   =   updates["Delta"]
            stall!(stall, SC, iter, Delta)

            if updates["Delta"] < tol
                @info "Converged within tolerance = $(tol)"
                break
            end

        end

        return (converged = Delta < tol, iterations = SelfConsParams[:iter], residual = Float64(Delta), escapes = stall.escapes)
    end

    function FixedPoint!(SC::SelfCons, fileName::String; tol::Float64=1e-6, max_iter::Int64=100, checkpoint_interval::Int64 = 10,
                         stall_window::Int64=0, stall_drop::Float64=10.0, escape_iters::Int64=300,
                         escape_alpha::Float64=Float64(get(SC.Update_kwargs, :alpha, 0.5)), _extra...)

        SelfConsParams  =   Dict(:iter => 0, :max_iter => max_iter, :tol => tol, :checkpoint_interval => checkpoint_interval)
        stall           =   Stall(SC, stall_window, stall_drop, escape_iters, escape_alpha)
        Delta           =   stall.r0

        @info "Beginning Iterations..."
        for iter in 1:max_iter

            SelfConsParams[:iter]  =   SelfConsParams[:iter] + 1

            escaping    =   stall.left > 0      ##  simple mixing, its kwargs not kept
            updates =   escaping ? SimpleMixing(SC.VIns[end], SC.VOuts[end], SC.F ; F_args = SC.F_args, F_kwargs = SC.F_kwargs, alpha = stall.alpha) :
                                   SC.Update(SC.VIns[end], SC.VOuts[end], SC.F ; F_args = SC.F_args, F_kwargs = SC.F_kwargs, SC.Update_kwargs..., SelfConsParams...)

            escaping || (SC.Update_kwargs  =   get(updates, "kwargs", SC.Update_kwargs))
            SC.F_args         =   get(updates, "F_args", SC.F_args)
            SC.F_kwargs       =   get(updates, "F_kwargs", SC.F_kwargs)

            push!(SC.VIns, updates["VInNext"])
            push!(SC.VOuts, updates["VOutNext"])

            Delta   =   updates["Delta"]
            stall!(stall, SC, iter, Delta)

            if iter == 1 || (iter % checkpoint_interval) == 0 || iter == max_iter
                save_checkpoint(fileName, SC, SelfConsParams)
                @info "Checkpoint Saved in $(fileName)."
            end

            if updates["Delta"] < tol
                @info "Converged within tolerance = $(tol)"

                save_checkpoint(fileName, SC, SelfConsParams)
                @info "Result Saved in $(fileName)."

                break
            end

        end

        return (converged = Delta < tol, iterations = SelfConsParams[:iter], residual = Float64(Delta), escapes = stall.escapes)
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
        n       =   length(x)
        cplx    =   eltype(x) <: Complex
        re(z)   =   cplx ? vcat(real(z), imag(z)) : Float64.(z)
        cx(r)   =   cplx ? complex.(r[1:n], r[n+1:end]) : r
        r0      =   re(x)
        f0      =   re(F(cx(r0), F_args... ; F_kwargs...))
        J       =   zeros(length(r0), length(r0))
        for j in eachindex(r0)
            r       =   copy(r0)
            r[j]    +=  h
            J[:, j] =   (re(F(cx(r), F_args... ; F_kwargs...)) .- f0) ./ h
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