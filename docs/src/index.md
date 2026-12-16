# [Minimum time manoeuvres of a ship towing streamers](@id navigation)

## Introduction

In marine seismic exploration, a ship tows long cables, called *streamers*, that carry sensors. At the end of
each line, the ship has to turn and to be back on the next line, with the streamers straight
behind it, as fast as possible. We consider a ship moving at unit speed, in a constant current of speed
``w < 1`` along the ``x`` axis. Its heading is ``\theta`` and its turning rate ``u`` is bounded. The streamer is made of
``N`` segments of length ``\ell``, the ``k``-th one making the angle ``\beta_k`` with the ship:
```math
\begin{cases}
  t_f \to \min,\\
  \dot{x} = w + \cos\theta, \quad \dot{y} = \sin\theta, \quad \dot{\theta} = u, \quad |u| \leq 1,\\
  \displaystyle \dot{\beta}_k = -u - \frac{1}{\ell} \left( \prod_{j=1}^{k-1} \cos(\beta_j - \beta_{j-1}) \right)
  \sin(\beta_k - \beta_{k-1}), \quad k = 1, \dots, N,
\end{cases}
```
with ``\beta_0 = 0``. The position and the heading are prescribed at both ends, and the streamer is aligned
with the ship at both ends, ``\beta_k(0) = \beta_k(t_f) = 0``.

Without streamer this is a problem of Zermelo, Markov and Dubins, studied together with its extensions in [^1];
the case of two segments is treated in [^2]. This page is a port to
[OptimalControl.jl](https://control-toolbox.org/OptimalControl.jl) of two notebooks of the former
[ct gallery](https://ct.gitlabpages.inria.fr/gallery/), written by students of Polytech Nice Sophia:
[two segments](https://ct.gitlabpages.inria.fr/gallery/nav/nav.html) by Yunuo Du, and
[``N`` segments](https://ct.gitlabpages.inria.fr/gallery/nav/nav-julia-gen.html) by P. Negre and M. Sadak.

```@example main
using OptimalControl
using NLPModelsIpopt
using Plots
using Printf
nothing # hide
```

## Problem definition

The same model serves for any number of segments. The cost contains a term ``\mu \int_0^{t_f} u^2\,\mathrm{d}s``,
with ``\mu = 0`` by default, that smooths the control when the streamer is long.

```@example main
function dynamics(x, u, w, ℓ)
    θ, β = x[3], x[4:end]
    γ = [β[1]; diff(β)]                                # angles between consecutive segments
    c = cumprod([one(γ[1]); cos.(γ[1:(end - 1)])])     # speeds of the joints along the segments
    return [[w + cos(θ), sin(θ), u]; -u .- c .* sin.(γ) ./ ℓ]
end

function navigation(; N, ℓ, w, θ0, θf, μ=0.0)
    ocp = @def begin
        tf ∈ R, variable
        s ∈ [0, tf], time
        x ∈ R^(3 + N), state
        u ∈ R, control
        x(0) == [0; 0; θ0; zeros(N)]
        x(tf) == [4; 7; θf; zeros(N)]
        -1 ≤ u(s) ≤ 1
        1 ≤ tf ≤ 100
        ẋ(s) == dynamics(x(s), u(s), w, ℓ)
        tf + μ * ∫(u(s)^2) → min
    end
    return ocp
end
nothing # hide
```

The problem has several local solutions, since the ship may turn to the left or to the right, and do one
more loop. We thus start the solver from several guesses: a straight line travelled in different times, with a
small control of either sign. The best solution is kept.

```@example main
function best_solution(ocp; N, θ0, θf, times, grid_size=200)
    best = nothing
    for τ in times, ν in (0.1, -0.1)
        init = @init ocp begin
            tf := τ
            x(s) := [4s / τ; 7s / τ; θ0 + (θf - θ0) * s / τ; zeros(N)]
            u(s) := ν
        end
        sol = solve(ocp; init=init, grid_size=grid_size, scheme=:midpoint, max_iter=1000, display=false)
        successful(sol) || continue
        if isnothing(best) || objective(sol) < objective(best)
            best = sol
        end
    end
    return best
end

# ship every Δ units of time, with its streamer
function trajectory!(plt, sol; N, ℓ, Δ, title="")
    x, tf = state(sol), variable(sol)
    ts = range(0, tf; length=400)
    plot!(plt, [x(t)[1] for t in ts], [x(t)[2] for t in ts]; color=1, lw=2, label="", aspect_ratio=:equal, title, titlefontsize=10)
    for t in [0:Δ:tf; tf]
        q = x(t)
        X, Y = [q[1]], [q[2]]
        for k in 1:N
            a = q[3] + q[3 + k]
            push!(X, X[end] - ℓ * cos(a))
            push!(Y, Y[end] - ℓ * sin(a))
        end
        plot!(plt, X, Y; color=:black, lw=1, marker=:circle, markersize=1.5, label="")
        scatter!(plt, [q[1]], [q[2]]; color=:red, markersize=3, markerstrokewidth=0, label="")
    end
    return plt
end
nothing # hide
```

## Two segments

The ship leaves with the heading ``\pi/7`` in a strong current, ``w = 0.8``, and we ask for three different final
headings. The headings ``-\pi/2`` and ``3\pi/2`` are the same direction, but the ship turns clockwise in one
case and anticlockwise in the other.

```@example main
two = (N=2, ℓ=0.6, w=0.8, θ0=π / 7)
cases = (("π/2", π / 2), ("-π/2", -π / 2), ("3π/2", 3π / 2))
sols = map(cases) do (name, θf)
    sol = best_solution(navigation(; two..., θf); N=2, θ0=two.θ0, θf, times=(9.0, 15.0, 20.0, 30.0))
    @printf("θf = %4s: tf = %.6f\n", name, variable(sol))
    sol
end
nothing # hide
```

```@example main
plt = plot(; layout=(1, 3), size=(900, 450))
for (i, sol) in enumerate(sols)
    trajectory!(plt[i], sol; N=2, ℓ=two.ℓ, Δ=1, title="θf = $(cases[i][1]), tf = $(round(variable(sol); digits=2))")
end
plt
```

*Trajectories for the three final headings. The ship is the red dot, drawn with its two segments at every unit of
time; the current goes to the right.*

### Maximum principle

The Hamiltonian is affine in the control, and the factor of ``u`` is the switching function
```math
H_1 = p_\theta - \sum_{k=1}^N p_{\beta_k}.
```
The maximising control is ``1`` when ``H_1 > 0`` and ``-1`` when ``H_1 < 0``; intermediate values are only possible
on singular arcs, where ``H_1`` vanishes. The costate given by the direct method allows to check it.

```@example main
switching(sol, N) = t -> (p = costate(sol)(t); p[3] - sum(p[4:(3 + N)]))

function control_plot(sol, N; steps=200)
    tf, u = variable(sol), control(sol)
    h = tf / steps                                     # step of the discretisation
    mean_u(s) = (u(max(s - h, 0)) + 2u(s) + u(min(s + h, tf))) / 4
    ts = range(0, tf; length=800)
    H1 = switching(sol, N).(ts)
    plot(ts, u.(ts); label="u", color=1, alpha=0.3, xlabel="s", legend=:outerright, size=(800, 280))
    plot!(ts, mean_u.(ts); label="u (averaged)", color=1, lw=2)
    plot!(ts, H1 / maximum(abs, H1); label="H₁ (scaled)", color=2)
end
control_plot(sols[1], 2)
```

```@example main
control_plot(sols[3], 2)
```

*Control and switching function, scaled to have maximum 1, for the final headings ``\pi/2`` (first figure) and
``3\pi/2`` (second one). The control is at its bounds where the switching function is not zero, with the same sign. Where
the switching function vanishes, on a singular arc, the discretised control (light line) jumps from one step to the next; this is
an artefact of the direct method, which hardly sees these oscillations since they cancel out in the dynamics. The average
over neighbouring steps (thick line) removes them and shows the intermediate values of the singular control.*

## A u-turn with ten segments

The ship now follows a line that makes the angle ``\phi = \pi/4`` with the ``x`` axis, and has to come back along a
parallel line in the opposite direction, with a streamer of ten segments of total length ``1`` and ``w = 0.4``. Its heading
is thus ``\phi`` at the beginning and ``\phi - \pi`` at the end; because of the current, the velocity over the ground has
another direction.

```@example main
ten = (N=10, ℓ=0.1, w=0.4, θ0=π / 4, θf=π / 4 - π)
μ = 0.0199
ocp = navigation(; ten..., μ)
sol = best_solution(ocp; N=10, θ0=ten.θ0, θf=ten.θf, times=(9.0, 15.0, 20.0))
fine = solve(ocp; init=sol, grid_size=800, scheme=:midpoint, max_iter=1000, display=false)
for (n, s) in ((200, sol), (800, fine))
    @printf("%d steps: tf = %.4f, cost %.4f  %s\n", n, variable(s), objective(s), successful(s))
end
```

```@example main
trajectory!(plot(; size=(600, 600)), fine; N=10, ℓ=ten.ℓ, Δ=0.5)
```

```@example main
ts = range(0, variable(fine); length=600)
plt = plot(; layout=(2, 1), size=(800, 500), legend=:outerright, xlabel="s")
for k in 1:10
    plot!(plt[1], ts, t -> state(fine)(t)[3 + k]; label="β$k", color=cgrad(:viridis)[(k - 1) / 9], ylabel="angles")
end
plot!(plt[2], ts, control(fine).(ts); label="u", ylabel="control")
```

*Trajectory of the ship and its streamer, every half unit of time, then the angles of the segments and the control. The segments
follow one another: the last ones, at the end of the streamer, reach the largest angles. Before arriving, the ship turns to one
side and to the other, for shorter and shorter times, which straightens the streamer.*

The same manoeuvre is animated below.

```@example main
function animate(filename; N, ℓ, frames=150, fps=20)
    x, u, tf = state(fine), control(fine), variable(fine)
    path = [x(t)[1:2] for t in range(0, tf; length=400)]
    ts = range(0, tf; length=600)
    angles, us = [[x(t)[3 + k] for t in ts] for k in 1:N], u.(ts)
    anim = @animate for s in [range(0, tf; length=frames); fill(tf, fps)]      # one more second at the end
        plt = plot(; layout=@layout([a{0.45w} [b; c]]), size=(900, 480), legend=false)
        plot!(plt[1], first.(path), last.(path); color=:lightgray, lw=2, aspect_ratio=:equal, xlims=(-1.5, 5.5), ylims=(-1, 10.5), title="s = $(@sprintf("%.1f", s))", titlefontsize=10)
        q = x(s)
        a = q[3] .+ q[4:end]                                                   # directions of the segments
        X, Y = q[1] .- ℓ .* [0; cumsum(cos.(a))], q[2] .- ℓ .* [0; cumsum(sin.(a))]
        plot!(plt[1], X, Y; color=:black, lw=2)
        scatter!(plt[1], X[1:1], Y[1:1]; color=:red, markersize=5, markerstrokewidth=0)
        for k in 1:N
            plot!(plt[2], ts, angles[k]; color=cgrad(:viridis)[(k - 1) / (N - 1)], ylabel="angles")
        end
        plot!(plt[3], ts, us; color=1, ylabel="control", xlabel="s")
        vline!(plt[2], [s]; color=:red)
        vline!(plt[3], [s]; color=:red)
    end
    gif(anim, filename; fps=fps, show_msg=false)
    return nothing
end
animate("u_turn.gif"; N=10, ℓ=ten.ℓ)
```

![U-turn of a ship with a streamer of ten segments](u_turn.gif)

*The u-turn: on the left the ship (red dot) and its streamer along the trajectory, on the right the angles
of the ten segments and the control, with the current time in red.*

## Reproducibility

```@setup main
using Pkg
using InteractiveUtils
```

```@example main
using Markdown # hide
Markdown.parse(join([ # hide
    "| Download | Contents |", # hide
    "| :--- | :--- |", # hide
    "| [`Project.toml`](assets/Project.toml) | the packages this documentation depends on directly |", # hide
    "| [`Manifest.toml`](assets/Manifest.toml) | the exact version of every package in the resolved dependency tree |", # hide
], "\n")) # hide
```

::: details Environment used to build this documentation

**Julia version and operating system**

```@example main
versioninfo() # hide
```

**Direct dependencies**

```@example main
Pkg.status() # hide
```

**Full dependency tree**

```@example main
Pkg.status(; mode = PKGMODE_MANIFEST) # hide
```

:::

## References

[^1]: Caillau, J.-B.; Maslovskaya, S.; Mensch, T.; Moulinier, T.; Pomet, J.-B. Zermelo-Markov-Dubins problem and extensions in marine navigation. *Proceedings of the 58th IEEE Conference on Decision and Control* (2019), 517-522. [doi:10.1109/CDC40024.2019.9029293](https://doi.org/10.1109/CDC40024.2019.9029293).

[^2]: Sacchelli, L.; Caillau, J.-B.; Combot, T.; Pomet, J.-B. Zermelo-Markov-Dubins with two trailers. *IFAC-PapersOnLine* **54** (2021), no. 19, 249-254. [doi:10.1016/j.ifacol.2021.11.086](https://doi.org/10.1016/j.ifacol.2021.11.086).
