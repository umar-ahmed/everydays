import { describe, expect, it } from 'vite-plus/test'
import { accelerate, energy, FIGURE_EIGHT, makePreset, momentum, PRESETS, step, type Bodies } from './nbody.ts'

const run = (b: Bodies, physics: { G: number; softening: number; damping: number }, dt: number, steps: number) => {
  const acc = new Float32Array(b.n * 3)
  accelerate(b, physics, acc)
  for (let s = 0; s < steps; s++) step(b, acc, physics, dt)
}

/** Float64 copies, so the tests measure the integrator and not float32 rounding. */
const f64 = (b: Bodies): Bodies => ({
  n: b.n,
  pos: Float64Array.from(b.pos) as never,
  vel: Float64Array.from(b.vel) as never,
})

describe('leapfrog', () => {
  it('flies the figure-eight choreography around and back to where it started', () => {
    const { bodies } = makePreset('figure-eight', 3, { spin: 1, massSpread: 0 })
    const b = f64(bodies)
    const physics = { G: 1, softening: 0, damping: 0 }
    const start = Array.from(b.pos)
    const e0 = energy(b, physics)
    const dt = 0.001
    run(b, physics, dt, Math.round(FIGURE_EIGHT.period / dt))
    for (let i = 0; i < 3; i++) {
      expect(Math.hypot(b.pos[i * 4] - start[i * 4], b.pos[i * 4 + 2] - start[i * 4 + 2])).toBeLessThan(0.01)
    }
    expect(Math.abs((energy(b, physics) - e0) / e0)).toBeLessThan(1e-6)
  })

  it('keeps a planet on its orbit: energy and radius stay put over many orbits', () => {
    const b: Bodies = {
      n: 2,
      pos: new Float64Array([0, 0, 0, 1, 1, 0, 0, 1e-6]) as never,
      vel: new Float64Array([0, 0, 0, 0, 0, 0, 1, 0]) as never,
    }
    const physics = { G: 1, softening: 0, damping: 0 }
    const e0 = energy(b, physics)
    let rMin = Infinity
    let rMax = 0
    const acc = new Float32Array(6)
    accelerate(b, physics, acc)
    // Ten orbits at 200 steps each.
    for (let s = 0; s < 2000 * Math.PI; s++) {
      step(b, acc, physics, 0.005)
      const r = Math.hypot(b.pos[4] - b.pos[0], b.pos[6] - b.pos[2])
      rMin = Math.min(rMin, r)
      rMax = Math.max(rMax, r)
    }
    expect(rMin).toBeGreaterThan(0.995)
    expect(rMax).toBeLessThan(1.005)
    expect(Math.abs((energy(b, physics) - e0) / e0)).toBeLessThan(1e-4)
  })

  it('conserves momentum and keeps energy bounded in a softened collapse', () => {
    const { bodies, setup } = makePreset('cloud', 96, { spin: 1, massSpread: 0.8 })
    const b = f64(bodies)
    const physics = { G: setup.G, softening: setup.softening, damping: 0 }
    const e0 = energy(b, physics)
    run(b, physics, setup.dt, 600)
    for (const p of momentum(b)) expect(Math.abs(p)).toBeLessThan(1e-6)
    expect(Math.abs((energy(b, physics) - e0) / e0)).toBeLessThan(0.02)
  })

  it('loses energy with damping', () => {
    const { bodies, setup } = makePreset('cloud', 48, { spin: 1, massSpread: 0 })
    const b = f64(bodies)
    const physics = { G: setup.G, softening: setup.softening, damping: 0.5 }
    const e0 = energy(b, physics)
    run(b, physics, setup.dt, 300)
    expect(energy(b, physics)).toBeLessThan(e0)
  })
})

describe('presets', () => {
  for (const name of PRESETS) {
    it(`${name}: finite, at rest overall, with the reserved bodies first`, () => {
      const { bodies, setup } = makePreset(name, 512, { spin: 1, massSpread: 0.5 })
      expect(bodies.pos.every(Number.isFinite)).toBe(true)
      expect(bodies.vel.every(Number.isFinite)).toBe(true)
      for (const p of momentum(bodies)) expect(Math.abs(p)).toBeLessThan(1e-5)
      let total = 0
      for (let i = 0; i < bodies.n; i++) total += bodies.pos[i * 4 + 3]
      expect(total).toBeCloseTo(setup.totalMass, name === 'planets' ? 1 : 3)
    })
  }

  it('galaxy disks start in near-circular orbits about their cores', () => {
    const { bodies, setup } = makePreset('galaxies', 2000, { spin: 1, massSpread: 0 })
    const physics = { G: setup.G, softening: setup.softening, damping: 0 }
    // Run one disk alone for a while: it should keep its size.
    const half = 1000
    const idx = [0, ...Array.from({ length: half - 1 }, (_, k) => k + 2)]
    const b: Bodies = {
      n: idx.length,
      pos: Float32Array.from(idx.flatMap((i) => Array.from(bodies.pos.subarray(i * 4, i * 4 + 4)))),
      vel: Float32Array.from(idx.flatMap((i) => Array.from(bodies.vel.subarray(i * 4, i * 4 + 4)))),
    }
    const radius = () => {
      let s = 0
      for (let i = 1; i < b.n; i++)
        s += Math.hypot(b.pos[i * 4] - b.pos[0], b.pos[i * 4 + 1] - b.pos[1], b.pos[i * 4 + 2] - b.pos[2])
      return s / (b.n - 1)
    }
    const r0 = radius()
    run(b, physics, setup.dt, 150)
    expect(radius() / r0).toBeGreaterThan(0.9)
    expect(radius() / r0).toBeLessThan(1.1)
  })
})
