/**
 * The wind and the blade bend, in plain TypeScript. `grass.ts` mirrors these formulas in the
 * vertex shader; the tests check their properties here.
 *
 * Wind at a point = the base wind (strength × direction), swollen by gust fronts that roll
 * downwind at the wind speed, plus swirl: the curl of a smooth scalar potential ψ. A curl
 * field (∂ψ/∂z, −∂ψ/∂x) has zero divergence, so it only ever turns the wind around, never
 * piling it up or draining it. The potential scrolls downwind with the base wind and evolves
 * at the turbulence frequency.
 */

export type WindParams = {
  /** Base wind, 0..2. */
  strength: number
  /** Degrees, the direction the wind blows toward, clockwise from +x seen from above. */
  direction: number
  /** World units per second the gusts and swirls travel. */
  speed: number
  gusts: number
  vorticity: number
  /** Spatial frequency of the swirl potential, per world unit. */
  curlScale: number
  /** How fast the swirls change shape, radians per second. */
  turbulence: number
}

/** The swirl potential: plane waves (direction angle, wavenumber, frequency, phase, amplitude). */
export const WAVES: [number, number, number, number, number][] = [
  [0.3, 1.0, 1.0, 0.0, 0.5],
  [1.9, 1.37, -0.8, 1.3, 0.4],
  [3.6, 0.71, 0.6, 2.1, 0.55],
  [4.4, 1.93, 1.3, 4.0, 0.25],
  [5.6, 2.61, -1.7, 5.2, 0.18],
  [2.7, 3.3, 2.1, 0.7, 0.12],
]

/** Gust fronts: wavenumber along the wind, and how much they bow across it. */
export const GUST_K = 0.42
export const GUST_BOW = 1.4
export const GUST_BOW_K = 0.23

export const dirOf = (degrees: number): [number, number] => {
  const a = (degrees * Math.PI) / 180
  return [Math.cos(a), Math.sin(a)]
}

/** ψ and its gradient at swirl-space point (qx, qz), time τ. */
export function potential(qx: number, qz: number, tau: number) {
  let psi = 0
  let dx = 0
  let dz = 0
  for (const [angle, k, w, phase, amp] of WAVES) {
    const ux = Math.cos(angle) * k
    const uz = Math.sin(angle) * k
    const arg = ux * qx + uz * qz + w * tau + phase
    psi += amp * Math.sin(arg)
    const c = amp * Math.cos(arg)
    dx += c * ux
    dz += c * uz
  }
  return { psi, dx, dz }
}

/** 0..1: how much a gust front is passing over (x, z) at time t. */
export function gust(x: number, z: number, t: number, p: WindParams) {
  const [dx, dz] = dirOf(p.direction)
  const along = x * dx + z * dz - p.speed * t
  const across = -x * dz + z * dx
  const s = 0.5 + 0.5 * Math.sin(along * GUST_K + GUST_BOW * Math.sin(across * GUST_BOW_K))
  return s ** 4
}

/** The wind vector (x, z) at (x, z), time t. */
export function windAt(x: number, z: number, t: number, p: WindParams): [number, number] {
  const [dx, dz] = dirOf(p.direction)
  const g = 1 + 1.6 * p.gusts * gust(x, z, t, p)
  const qx = (x - dx * p.speed * t) * p.curlScale
  const qz = (z - dz * p.speed * t) * p.curlScale
  const { dx: px, dz: pz } = potential(qx, qz, t * p.turbulence)
  // Gradient taken in swirl space so the swirl's strength doesn't depend on its scale.
  const swirl = 0.8 * p.vorticity * (0.4 + 0.6 * g)
  return [dx * p.strength * g + swirl * pz, dz * p.strength * g - swirl * px]
}

/** The most a blade folds over, radians. */
export const MAX_BEND = 1.35

/** Bend angle from wind speed: linear for a breeze, saturating in a storm; stiffer bends less. */
export const bendAngle = (wind: number, stiffness: number) =>
  MAX_BEND * (1 - Math.exp(-wind / Math.max(stiffness, 1e-3)))

/**
 * A blade of height h bent into a circular arc of total angle Φ: the point at fraction v up the
 * blade, as (sideways, up). The arc keeps the blade's length as it bends.
 */
export function arcPoint(v: number, h: number, phi: number): [number, number] {
  const f = Math.max(phi, 1e-3)
  const r = h / f
  return [r * (1 - Math.cos(f * v)), r * Math.sin(f * v)]
}

/** Spring-back of a pushed blade, `age` seconds after the push moves on: a damped swing. */
export const pushStrength = (age: number) => Math.exp(-2.4 * age) * Math.cos(6.5 * age)
