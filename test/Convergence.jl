##  Real-split Anderson, saddle escape, Jacobian, residual history and atomic checkpoints.

##  An R-linear complex map: F depends on x and conj(x), as a mean-field map does.
function problem_rlinear(; N::Int = 20, seed::Int = 3)
    rng     = MersenneTwister(seed)
    A       = 0.4 .* randn(rng, ComplexF64, N, N) ./ sqrt(N)
    B       = 0.4 .* randn(rng, ComplexF64, N, N) ./ sqrt(N)
    b       = randn(rng, ComplexF64, N)
    F(x)    = A * x .+ B * conj.(x) .+ b
    return (F = F, x0 = zeros(ComplexF64, N))
end

@testset "real_split = Anderson on [Re x; Im x]" begin
    p       = problem_rlinear()
    n       = length(p.x0)
    re(z)   = vcat(real(z), imag(z))
    cx(r)   = complex.(r[1:n], r[n+1:end])
    Fr(r)   = re(p.F(cx(r)))
    kw      = Dict{Symbol, Any}(:alpha => 0.3, :m => 6, :restart => 10.0)
    x, y    = p.x0, p.F(p.x0)
    xr, yr  = re(p.x0), Fr(re(p.x0))
    kc      = merge(kw, Dict{Symbol, Any}(:real_split => true))
    kr      = copy(kw)
    for _ in 1:15
        oc  = AndersonMixing(x, y, p.F; kc...)
        orr = AndersonMixing(xr, yr, Fr; kr...)
        @test re(oc["VInNext"]) ≈ orr["VInNext"] rtol = 1e-10
        @test oc["Delta"] ≈ maximum(abs, cx(orr["VOutNext"]) .- cx(orr["VInNext"])) rtol = 1e-8
        x, y, kc    = oc["VInNext"], oc["VOutNext"], oc["kwargs"]
        xr, yr, kr  = orr["VInNext"], orr["VOutNext"], orr["kwargs"]
    end
    @test kc[:real_split] === true
end

@testset "real_split converges an R-linear map" begin
    p   = problem_rlinear()
    sc  = SelfCons(p.F, AndersonMixing, p.x0; Update_kwargs = Dict{Symbol, Any}(:alpha => 0.3, :m => 8, :restart => 10.0, :real_split => true))
    st  = with_logger(NullLogger()) do
        FixedPoint!(sc; tol = 1e-10, max_iter = 200)
    end
    @test st.converged
    @test st.escapes == 0
    @test maximum(abs, p.F(sc.VIns[end]) .- sc.VIns[end]) < 1e-9
end

@testset "default FixedPoint! is unchanged and reports its status" begin
    p   = problem_mixed_spectrum()
    for (mname, (Update, kwargs)) in mixing_methods()
        sc, n   = run_problem(p, Update, kwargs; tol = 1e-8, max_iter = 2000)
        sc2     = SelfCons(p.F, Update, p.x0; F_args = p.F_args, F_kwargs = copy(p.F_kwargs), Update_kwargs = copy(kwargs))
        st      = with_logger(NullLogger()) do
            FixedPoint!(sc2; tol = 1e-8, max_iter = 2000)
        end
        @test sc2.VIns[end] == sc.VIns[end]
        @test st.iterations == length(sc2.VOuts) - 1
        @test st.residual == Residuals(sc2)[end]
        @test sc2.Status === st
        @test length(Residuals(sc2)) == length(sc2.VOuts)
    end
end

##  A saddle at x1 = 0 (eigenvalue 1 + c) and minima at x1 = ±1 (eigenvalue 1 - 2c): Anderson converges onto the saddle,
##  the escape steps off it along x1 to a minimum and certifies it (lambda = rightmost eigenvalue there). c = 0.005 is a
##  weak saddle that simple mixing (growth 1 + alpha c per iteration) would take thousands of iterations to leave.
@testset "saddle escape" begin
    for c in (0.4, 0.005)
        F(x)    = [x[1] + c * x[1] * (1 - x[1]^2), 0.5 * x[2]]
        run(; opts...) = with_logger(NullLogger()) do
            sc  = SelfCons(F, AndersonMixing, [1e-9, 0.3]; Update_kwargs = Dict{Symbol, Any}(:alpha => 0.3, :m => 4, :restart => 10.0))
            sc, FixedPoint!(sc; tol = 1e-10, max_iter = 500, opts...)
        end
        sc0, st0    = run()
        @test st0.converged && abs(sc0.VIns[end][1]) < 1e-6 && st0.escapes == 0 && isnan(st0.lambda)
        sc1, st1    = run(stall_window = 100)
        @test st1.converged && abs(abs(sc1.VIns[end][1]) - 1) < 1e-6
        @test st1.escapes >= 1
        @test st1.lambda ≈ max(1 - 2c, 0.5) atol = 1e-4
        @test st1.iterations == length(sc1.VOuts) - 1
    end
end

##  A ring of fixed points |(x1, x2)| = 1 (eigenvalue exactly 1 along it, radial 1 - 2b) and a weak saddle in x3
##  (eigenvalue 1 + c at x3 = 0, minima at x3 = ±1 with 1 - 2c). With the ring's rotation as null direction the escape
##  leaves x3 = 0, lambda is the rightmost eigenvalue off the ring's tangent, and Stability gives the same number.
@testset "saddle escape with a symmetry direction" begin
    b, c    = 0.3, 0.004
    F(x)    = (s = 1 + b * (1 - x[1]^2 - x[2]^2); [s * x[1], s * x[2], x[3] + c * x[3] * (1 - x[3]^2)])
    rot(x)  = reshape([-x[2], x[1], 0.0], 3, 1)
    sc, st  = with_logger(NullLogger()) do
        sc  = SelfCons(F, AndersonMixing, [0.6, 0.5, 1e-9]; Update_kwargs = Dict{Symbol, Any}(:alpha => 0.3, :m => 6, :restart => 10.0))
        sc, FixedPoint!(sc; tol = 1e-10, max_iter = 1000, stall_window = 100, null_directions = rot)
    end
    x       = sc.VIns[end]
    @test st.converged && abs(hypot(x[1], x[2]) - 1) < 1e-8 && abs(abs(x[3]) - 1) < 1e-6
    @test st.escapes >= 1
    @test st.lambda ≈ 1 - 2c atol = 1e-3
    @test Stability(F, x; null_directions = rot) ≈ 1 - 2c atol = 1e-3
    @test Stability(F, [1.0, 0.0, 0.0]; null_directions = rot) ≈ 1 + c atol = 1e-3
    @test st.iterations == length(sc.VOuts) - 1
end

##  Many saddles: the stationary points of E = Σ cos(π x_i) + 0.4 Σ cos(π (x_i + x_i+1)) on a ring of 12, as fixed points of
##  x - 0.05 ∇E, next to a stable block. From these two starts Anderson, restarted after each kick, went from saddle to
##  saddle (17 escapes, no convergence in 2000 iterations) before the simple-mixing descent; with it both end in a minimum.
@testset "saddle escape through many saddles" begin
    n, a, h = 12, 0.4, 0.05
    gradE(x) = [-π * sin(π * x[i]) - a * π * (sin(π * (x[i] + x[mod1(i + 1, n)])) + sin(π * (x[mod1(i - 1, n)] + x[i]))) for i in 1:n]
    F(x)    = [x[1:n] .- h .* gradE(x[1:n]); 0.2 .* x[n+1:end]]
    for s in (8, 16)
        sc  = SelfCons(F, AndersonMixing, [0.6 .* randn(Xoshiro(s), n); randn(Xoshiro(100 + s), 4)];
                       Update_kwargs = Dict{Symbol, Any}(:alpha => 0.3, :m => 20, :restart => 10.0))
        st  = with_logger(NullLogger()) do
            FixedPoint!(sc; tol = 1e-8, max_iter = 2000, stall_window = 50)
        end
        @test st.converged && st.lambda <= 1.001 && st.escapes >= 1
        @test maximum(real, eigvals(Jacobian(F, sc.VIns[end]))) < 1     ##  a minimum of E
    end
end

##  escape = false: a stall only clears the history; no eigenvalue is computed and the saddle is kept
@testset "stall restart without the escape" begin
    F(x)    = [x[1] + 0.005 * x[1] * (1 - x[1]^2), 0.5 * x[2]]
    sc, st  = with_logger(NullLogger()) do
        sc  = SelfCons(F, AndersonMixing, [1e-9, 0.3]; Update_kwargs = Dict{Symbol, Any}(:alpha => 0.3, :m => 4, :restart => 10.0))
        sc, FixedPoint!(sc; tol = 1e-10, max_iter = 500, stall_window = 20, escape = false)
    end
    @test st.converged && abs(sc.VIns[end][1]) < 1e-6 && st.escapes == 0 && isnan(st.lambda)
end

@testset "Jacobian" begin
    p   = problem_rlinear(; N = 6)
    ##  the map is affine, so column j is F(e_j) - F(0) for Re x_j and F(i e_j) - F(0) for Im x_j, as [Re; Im]
    re(z)   = vcat(real(z), imag(z))
    E, F0   = Matrix{ComplexF64}(I, 6, 6), p.F(zeros(ComplexF64, 6))
    exact   = hcat([re(p.F(E[:, j]) .- F0) for j in 1:6]..., [re(p.F(im .* E[:, j]) .- F0) for j in 1:6]...)
    @test Jacobian(p.F, p.x0 .+ 0.1) ≈ exact rtol = 1e-6
    Fl(x; s) = s .* x
    @test Jacobian(Fl, [1.0, 2.0]; F_kwargs = Dict{Symbol, Any}(:s => 3.0)) ≈ 3.0 .* Matrix(I, 2, 2) rtol = 1e-6
end

@testset "checkpoints are written atomically" begin
    p   = problem_mixed_spectrum()
    mktempdir() do dir
        file    = joinpath(dir, "checkpoint.jld2")
        sc      = SelfCons(p.F, AndersonMixing, p.x0; Update_kwargs = Dict{Symbol, Any}(:alpha => 0.5))
        st      = with_logger(NullLogger()) do
            FixedPoint!(sc, file; tol = 1e-8, max_iter = 50, checkpoint_interval = 5)
        end
        @test isfile(file)
        @test !isfile(file * ".part")
        @test read_checkpoint(file)["inputs"][end] == sc.VIns[end]
        @test st.iterations == length(sc.VOuts) - 1
    end
end
