/**
 * Softened Newtonian gravity, the leapfrog integrator and the presets, in plain TypeScript. The
 * CPU fallback runs this; the GPU kernels in `sim.ts` mirror `accelerate` and `step` exactly; the
 * tests check that the integrator conserves what it should.
 *
 * Units: G = 1 by default, lengths of a few units, total masses around 1.
 */

export type Bodies = {
  n: number
  /** x, y, z, mass per body. */
  pos: Float32Array
  /** vx, vy, vz, group (for colour) per body. */
  vel: Float32Array
}

export type Physics = {
  G: number
  /** Plummer softening length: forces go as r / (r² + ε²)^(3/2), so close passes stay finite. */
  softening: number
  /** Fraction of velocity lost per unit time. */
  damping: number
}

export const PRESETS = ['galaxies', 'figure-eight', 'planets', 'cloud'] as const
export type PresetName = (typeof PRESETS)[number]

/** Per preset: the physics and view it was set up for. */
export type PresetSetup = {
  G: number
  softening: number
  dt: number
  /** Camera distance from the origin. */
  distance: number
  /** A typical speed, for colouring by speed. */
  speed: number
  /** Bodies at the start of the arrays that clicks must not overwrite (suns, cores, the trio). */
  reserved: number
  /** A reference mass for sizing points: bodies this heavy are drawn at the base size. */
  mass: number
  totalMass: number
}

/** Accelerations from every body on every body (O(n²); massless bodies feel but don't pull). */
export function accelerate(b: Bodies, p: Physics, out: Float32Array) {
  const { n, pos } = b
  const eps2 = p.softening * p.softening
  out.fill(0)
  for (let j = 0; j < n; j++) {
    const mj = pos[j * 4 + 3]
    if (mj === 0) continue
    const xj = pos[j * 4]
    const yj = pos[j * 4 + 1]
    const zj = pos[j * 4 + 2]
    for (let i = 0; i < n; i++) {
      const dx = xj - pos[i * 4]
      const dy = yj - pos[i * 4 + 1]
      const dz = zj - pos[i * 4 + 2]
      const r2 = dx * dx + dy * dy + dz * dz + eps2
      if (r2 === 0) continue
      const s = mj / (r2 * Math.sqrt(r2))
      out[i * 3] += dx * s
      out[i * 3 + 1] += dy * s
      out[i * 3 + 2] += dz * s
    }
  }
  for (let k = 0; k < out.length; k++) out[k] *= p.G
}

/**
 * One kick-drift-kick leapfrog step. `acc` must hold the accelerations at the current positions
 * (call `accelerate` once after a reset) and is left holding them at the new ones. Leapfrog is
 * symplectic and time-reversible, so energy errors oscillate instead of piling up.
 */
export function step(b: Bodies, acc: Float32Array, p: Physics, dt: number) {
  const { n, pos, vel } = b
  const h = dt / 2
  for (let i = 0; i < n; i++) {
    vel[i * 4] += acc[i * 3] * h
    vel[i * 4 + 1] += acc[i * 3 + 1] * h
    vel[i * 4 + 2] += acc[i * 3 + 2] * h
    pos[i * 4] += vel[i * 4] * dt
    pos[i * 4 + 1] += vel[i * 4 + 1] * dt
    pos[i * 4 + 2] += vel[i * 4 + 2] * dt
  }
  accelerate(b, p, acc)
  const keep = Math.exp(-p.damping * dt)
  for (let i = 0; i < n; i++) {
    vel[i * 4] = (vel[i * 4] + acc[i * 3] * h) * keep
    vel[i * 4 + 1] = (vel[i * 4 + 1] + acc[i * 3 + 1] * h) * keep
    vel[i * 4 + 2] = (vel[i * 4 + 2] + acc[i * 3 + 2] * h) * keep
  }
}

/** Kinetic plus softened potential energy. */
export function energy(b: Bodies, p: Physics) {
  const { n, pos, vel } = b
  const eps2 = p.softening * p.softening
  let k = 0
  let u = 0
  for (let i = 0; i < n; i++) {
    const m = pos[i * 4 + 3]
    k += 0.5 * m * (vel[i * 4] ** 2 + vel[i * 4 + 1] ** 2 + vel[i * 4 + 2] ** 2)
    for (let j = i + 1; j < n; j++) {
      const dx = pos[j * 4] - pos[i * 4]
      const dy = pos[j * 4 + 1] - pos[i * 4 + 1]
      const dz = pos[j * 4 + 2] - pos[i * 4 + 2]
      u -= (p.G * m * pos[j * 4 + 3]) / Math.sqrt(dx * dx + dy * dy + dz * dz + eps2)
    }
  }
  return k + u
}

export function momentum(b: Bodies): [number, number, number] {
  const m: [number, number, number] = [0, 0, 0]
  for (let i = 0; i < b.n; i++) {
    for (let a = 0; a < 3; a++) m[a] += b.pos[i * 4 + 3] * b.vel[i * 4 + a]
  }
  return m
}

/** Seeded PRNG (mulberry32). */
export function rng(seed: number) {
  let s = seed >>> 0
  return () => {
    s = (s + 0x6d2b79f5) >>> 0
    let t = s
    t = Math.imul(t ^ (t >>> 15), t | 1)
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61)
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296
  }
}

const gauss = (rand: () => number) => Math.sqrt(-2 * Math.log(1 - rand())) * Math.cos(2 * Math.PI * rand())

/** Masses with a log-normal spread of `sigma`, scaled to sum to `total`. */
function masses(count: number, total: number, sigma: number, rand: () => number) {
  const m = Array.from({ length: count }, () => Math.exp(sigma * gauss(rand)))
  const sum = m.reduce((a, b) => a + b, 0)
  return m.map((v) => (v / sum) * total)
}

/** The figure-eight three-body choreography (Chenciner & Montgomery 2000), G = m = 1. */
export const FIGURE_EIGHT = {
  positions: [
    [0.97000436, -0.24308753],
    [-0.97000436, 0.24308753],
    [0, 0],
  ],
  velocities: [
    [0.466203685, 0.43236573],
    [0.466203685, 0.43236573],
    [-0.93240737, -0.86473146],
  ],
  period: 6.32591398,
}

type Options = { spin: number; massSpread: number; seed?: number }

/** Bodies and setup for a preset. Everything is in the x-z plane (y is up) unless tilted. */
export function makePreset(name: PresetName, n: number, o: Options): { bodies: Bodies; setup: PresetSetup } {
  const rand = rng(o.seed ?? 7)
  const pos = new Float32Array(n * 4)
  const vel = new Float32Array(n * 4)
  const set = (i: number, p: number[], v: number[], m: number, group: number) => {
    pos.set([p[0], p[1], p[2], m], i * 4)
    vel.set([v[0], v[1], v[2], group], i * 4)
  }
  let setup: PresetSetup

  if (name === 'galaxies') {
    const eps = 0.05
    setup = { G: 1, softening: eps, dt: 0.012, distance: 15, speed: 0.75, reserved: 2, mass: 0, totalMass: 2 }
    const half = Math.floor(n / 2)
    // Two disks, each a heavy core (index 0 and 1) holding 40% of its mass plus a disk of stars,
    // set on orbits that are bound to each other so they pass, tangle and merge.
    const disks = [
      { core: 0, from: 2, to: half + 1, centre: [-4, 0, -1.2], drift: [0.3, 0, 0.04], tilt: 0.35, turn: 1 },
      { core: 1, from: half + 1, to: n, centre: [4, 0, 1.2], drift: [-0.3, 0, -0.04], tilt: -1.0, turn: -1 },
    ]
    for (const [g, d] of disks.entries()) {
      const count = d.to - d.from
      const stars = masses(count, 0.6, o.massSpread, rand)
      const radii = Array.from({ length: count }, () => 0.25 + 2.3 * Math.sqrt(rand()))
      const sorted = [...radii.keys()].sort((a, b) => radii[a] - radii[b])
      let inside = 0.4
      const enclosed = new Float64Array(count)
      for (const k of sorted) {
        enclosed[k] = inside
        inside += stars[k]
      }
      const [ct, st] = [Math.cos(d.tilt), Math.sin(d.tilt)]
      const tilt = (v: number[]) => [v[0], v[1] * ct - v[2] * st, v[1] * st + v[2] * ct]
      set(d.core, d.centre, d.drift, 0.4, g)
      for (let k = 0; k < count; k++) {
        const r = radii[k]
        const a = rand() * Math.PI * 2
        const local = [r * Math.cos(a), 0.04 * gauss(rand), r * Math.sin(a)]
        const accel = (enclosed[k] * r) / (r * r + eps * eps) ** 1.5
        const v = o.spin * Math.sqrt(accel * r) * d.turn
        const lv = [-Math.sin(a) * v, 0, Math.cos(a) * v]
        const p = tilt(local)
        const w = tilt(lv)
        set(
          d.from + k,
          [p[0] + d.centre[0], p[1] + d.centre[1], p[2] + d.centre[2]],
          [w[0] + d.drift[0], w[1] + d.drift[1], w[2] + d.drift[2]],
          stars[k],
          g,
        )
      }
    }
    setup.mass = 1.2 / Math.max(1, n - 2)
  } else if (name === 'figure-eight') {
    setup = { G: 1, softening: 0.002, dt: 0.004, distance: 7, speed: 1.1, reserved: 3, mass: 0.004, totalMass: 3 }
    FIGURE_EIGHT.positions.forEach(([x, z], i) => {
      const [vx, vz] = FIGURE_EIGHT.velocities[i]
      set(i, [x, 0, z], [vx, 0, vz], 1, 0)
    })
    // Massless tracers on circular orbits around the dancing trio, which stirs them up.
    for (let i = 3; i < n; i++) {
      const r = 1.6 + 1.6 * Math.sqrt(rand())
      const a = rand() * Math.PI * 2
      const v = o.spin * Math.sqrt(3 / r)
      set(i, [r * Math.cos(a), 0.03 * gauss(rand), r * Math.sin(a)], [-Math.sin(a) * v, 0, Math.cos(a) * v], 0, 1)
    }
  } else if (name === 'planets') {
    setup = { G: 1, softening: 0.01, dt: 0.006, distance: 15, speed: 0.9, reserved: 8, mass: 1e-5, totalMass: 1 }
    set(0, [0, 0, 0], [0, 0, 0], 1, 0)
    const planets = [
      [0.7, 2e-4],
      [1.1, 6e-4],
      [1.6, 8e-4],
      [2.3, 3e-4],
      [3.6, 5e-3],
      [4.9, 2e-3],
      [6.2, 9e-4],
    ]
    const orbit = (i: number, r: number, m: number, group: number, incline: number) => {
      const a = rand() * Math.PI * 2
      const v = o.spin * Math.sqrt(1 / r)
      const y = Math.sin(a) * incline * r
      set(i, [r * Math.cos(a), y, r * Math.sin(a)], [-Math.sin(a) * v, 0, Math.cos(a) * v], m, group)
    }
    planets.forEach(([r, m], k) => orbit(k + 1, r, m, 1, 0.01))
    // An asteroid belt between the inner planets and the giant, and a scattered outer disk.
    const dust = masses(Math.max(0, n - 8), 1e-3, o.massSpread, rand)
    for (let i = 8; i < n; i++) {
      const belt = rand() < 0.6
      const r = belt ? 2.6 + 0.6 * rand() : 4.2 + 3.5 * rand()
      orbit(i, r, dust[i - 8], 2, 0.04 * rand())
    }
  } else {
    setup = { G: 1, softening: 0.08, dt: 0.01, distance: 11, speed: 0.6, reserved: 0, mass: 1 / n, totalMass: 1 }
    // A cold, uniform sphere, slowly spinning: it falls in on itself, bounces and settles.
    const R = 3
    const m = masses(n, 1, o.massSpread, rand)
    const omega = 0.35 * o.spin * Math.sqrt(1 / R ** 3)
    for (let i = 0; i < n; i++) {
      let p: number[]
      do p = [rand() * 2 - 1, rand() * 2 - 1, rand() * 2 - 1]
      while (p[0] ** 2 + p[1] ** 2 + p[2] ** 2 > 1)
      p = p.map((c) => c * R)
      const jitter = () => 0.015 * gauss(rand)
      set(i, p, [-p[2] * omega + jitter(), jitter(), p[0] * omega + jitter()], m[i], 0)
    }
  }

  const bodies = { n, pos, vel }
  // Put the centre of momentum at rest so the whole thing doesn't drift away.
  const total = Array.from({ length: n }, (_, i) => pos[i * 4 + 3]).reduce((a, b) => a + b, 0)
  const p = momentum(bodies)
  for (let i = 0; i < n; i++) for (let a = 0; a < 3; a++) vel[i * 4 + a] -= p[a] / total
  return { bodies, setup }
}
