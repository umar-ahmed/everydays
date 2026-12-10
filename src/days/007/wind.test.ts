import { describe, expect, it } from 'vite-plus/test'
import { arcPoint, bendAngle, dirOf, gust, MAX_BEND, pushStrength, windAt, type WindParams } from './wind.ts'

const params: WindParams = {
  strength: 0.7,
  direction: 30,
  speed: 1.5,
  gusts: 0.8,
  vorticity: 1,
  curlScale: 0.2,
  turbulence: 0.7,
}

describe('wind', () => {
  it('swirl is divergence-free: it turns the wind without piling it up', () => {
    // With no base wind or gusts, the field is pure curl.
    const p = { ...params, strength: 0, gusts: 0 }
    const h = 1e-3
    let maxDiv = 0
    let maxMag = 0
    for (let x = -8; x <= 8; x += 1.7) {
      for (let z = -8; z <= 8; z += 1.3) {
        const div =
          (windAt(x + h, z, 2, p)[0] - windAt(x - h, z, 2, p)[0]) / (2 * h) +
          (windAt(x, z + h, 2, p)[1] - windAt(x, z - h, 2, p)[1]) / (2 * h)
        maxDiv = Math.max(maxDiv, Math.abs(div))
        maxMag = Math.max(maxMag, Math.hypot(...windAt(x, z, 2, p)))
      }
    }
    expect(maxMag).toBeGreaterThan(0.3)
    expect(maxDiv).toBeLessThan(1e-5)
  })

  it('has real swirl: the curl term turns the wind away from the base direction', () => {
    const [dx, dz] = dirOf(params.direction)
    let maxTurn = 0
    for (let x = -8; x <= 8; x += 0.9) {
      const [wx, wz] = windAt(x, 1.3 * x, 0.5, params)
      maxTurn = Math.max(maxTurn, Math.abs(Math.asin((dx * wz - dz * wx) / Math.hypot(wx, wz))))
    }
    expect(maxTurn).toBeGreaterThan(0.3)
    const calm = { ...params, vorticity: 0 }
    const [cx, cz] = windAt(2, 3, 0.5, calm)
    expect(Math.abs(dx * cz - dz * cx)).toBeLessThan(1e-12)
  })

  it('gust fronts roll downwind at the wind speed', () => {
    const [dx, dz] = dirOf(params.direction)
    for (const [x, z] of [
      [0, 0],
      [3, -2],
      [-5, 4],
    ]) {
      const dt = 1.7
      const later = gust(x + dx * params.speed * dt, z + dz * params.speed * dt, 3 + dt, params)
      expect(later).toBeCloseTo(gust(x, z, 3, params), 10)
    }
    // And they come and go: a gusty field has both lulls and fronts.
    const samples = Array.from({ length: 200 }, (_, i) => gust(i * 0.1, 0, 0, params))
    expect(Math.min(...samples)).toBeLessThan(0.05)
    expect(Math.max(...samples)).toBeGreaterThan(0.9)
  })
})

describe('blades', () => {
  it('bend more in stronger wind and less when stiffer, never past the limit', () => {
    expect(bendAngle(0, 1)).toBe(0)
    expect(bendAngle(1, 1)).toBeGreaterThan(bendAngle(0.5, 1))
    expect(bendAngle(1, 2)).toBeLessThan(bendAngle(1, 1))
    expect(bendAngle(100, 1)).toBeLessThanOrEqual(MAX_BEND)
  })

  it('keep their length as they bend into an arc', () => {
    for (const phi of [0, 0.4, 1, MAX_BEND]) {
      let length = 0
      let [px, py] = arcPoint(0, 1.2, phi)
      for (let i = 1; i <= 400; i++) {
        const [x, y] = arcPoint(i / 400, 1.2, phi)
        length += Math.hypot(x - px, y - py)
        ;[px, py] = [x, y]
      }
      expect(length).toBeCloseTo(1.2, 3)
    }
    const [side, up] = arcPoint(1, 1, 1)
    expect(side).toBeGreaterThan(0.4)
    expect(up).toBeLessThan(0.9)
  })

  it('spring back after a push with a little overshoot', () => {
    expect(pushStrength(0)).toBe(1)
    const swing = Array.from({ length: 300 }, (_, i) => pushStrength(i / 100))
    expect(Math.min(...swing)).toBeLessThan(-0.05)
    expect(Math.abs(pushStrength(2.5))).toBeLessThan(0.01)
  })
})
