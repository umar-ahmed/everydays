import {
  Fn,
  If,
  Loop,
  clamp,
  dot,
  exp,
  float,
  hash,
  instanceIndex,
  instancedArray,
  instancedBufferAttribute,
  int,
  inverseSqrt,
  length,
  log,
  max,
  mix,
  pow,
  select,
  smoothstep,
  texture,
  uniform,
  uv,
  vec3,
  vec4,
} from 'three/tsl'
import { OrbitControls } from 'three/addons/controls/OrbitControls.js'
import * as THREE from 'three/webgpu'
import type { Node, StorageBufferNode } from 'three/webgpu'
import { accelerate, step, type Bodies, type Physics, type PresetSetup } from './nbody.ts'

export type Look = {
  /** 0..1: how much of each frame survives into the next. */
  trail: number
  pointSize: number
  colour: 'speed' | 'mass' | 'group' | 'white'
}

/** A click: one heavy attractor, or a burst of ordinary bodies. */
export type Spawn = {
  x: number
  y: number
  z: number
  vx: number
  vy: number
  vz: number
  count: number
  radius: number
  mass: number
  group: number
}

type F = Node<'float'>

const COLOUR_MODES = ['speed', 'mass', 'group', 'white'] as const

export const compactDevice = () => typeof screen !== 'undefined' && Math.min(screen.width, screen.height) < 600

/** Steps per frame: the time step dial is per step. */
const SUBSTEPS = 2

/**
 * Where bodies live and how they move. The GPU sim runs the O(n²) force sum in a compute shader
 * (one thread per body, a loop over all others); the CPU sim runs `nbody.ts` on fewer bodies.
 * Both expose their positions and velocities as nodes for the renderer.
 */
interface Sim {
  readonly n: number
  readonly positionNode: Node<'vec4'>
  readonly velocityNode: Node<'vec4'>
  load(b: Bodies, p: Physics): void
  advance(p: Physics, dt: number, steps: number): void
  spawn(s: Spawn, start: number, seed: number): void
  dispose(): void
}

class GpuSim implements Sim {
  readonly n: number
  readonly positionNode: Node<'vec4'>
  readonly velocityNode: Node<'vec4'>
  private renderer: THREE.WebGPURenderer
  private pos: StorageBufferNode<'vec4'>
  private vel: StorageBufferNode<'vec4'>
  private acc: StorageBufferNode<'vec4'>
  private kickDrift: THREE.ComputeNode
  private forceKick: THREE.ComputeNode
  private spawnKernel: THREE.ComputeNode
  private u = {
    G: uniform(1),
    eps2: uniform(0.0025),
    dt: uniform(0.01),
    keep: uniform(1),
    count: uniform(0, 'int'),
    spawnStart: uniform(0, 'int'),
    spawnCount: uniform(0, 'int'),
    spawnCentre: uniform(new THREE.Vector3()),
    spawnVelocity: uniform(new THREE.Vector3()),
    spawnRadius: uniform(0),
    spawnMass: uniform(0),
    spawnGroup: uniform(0),
    seed: uniform(0),
  }

  constructor(renderer: THREE.WebGPURenderer, n: number) {
    this.renderer = renderer
    this.n = n
    this.pos = instancedArray(new Float32Array(n * 4), 'vec4') as unknown as StorageBufferNode<'vec4'>
    this.vel = instancedArray(new Float32Array(n * 4), 'vec4') as unknown as StorageBufferNode<'vec4'>
    this.acc = instancedArray(new Float32Array(n * 4), 'vec4') as unknown as StorageBufferNode<'vec4'>
    this.positionNode = (this.pos as unknown as { toAttribute(): Node<'vec4'> }).toAttribute()
    this.velocityNode = (this.vel as unknown as { toAttribute(): Node<'vec4'> }).toAttribute()
    const { u, pos, vel, acc } = this

    // Kick by half a step with the old acceleration, then drift a whole step.
    this.kickDrift = Fn(() => {
      const v = vel.element(instanceIndex)
      const p = pos.element(instanceIndex)
      v.xyz.addAssign(acc.element(instanceIndex).xyz.mul(u.dt.mul(0.5)))
      p.xyz.addAssign(v.xyz.mul(u.dt))
    })().compute(n)

    // The force sum at the new positions (mirrors `accelerate`), then the second half kick.
    this.forceKick = Fn(() => {
      const pi = pos.element(instanceIndex).xyz
      const a = vec3(0).toVar()
      Loop({ start: int(0), end: u.count, type: 'int', condition: '<' }, ({ i: j }) => {
        const pj = pos.element(j)
        const d = pj.xyz.sub(pi)
        const inv = inverseSqrt(dot(d, d).add(u.eps2))
        a.addAssign(d.mul(pj.w.mul(inv).mul(inv).mul(inv)))
      })
      const g = a.mul(u.G)
      acc.element(instanceIndex).xyz.assign(g)
      const v = vel.element(instanceIndex)
      v.xyz.assign(v.xyz.add(g.mul(u.dt.mul(0.5))).mul(u.keep))
    })().compute(n)

    // Overwrite a run of bodies (wrapping) with a ball of new ones at the click.
    this.spawnKernel = Fn(() => {
      const k = int(instanceIndex)
      If(k.lessThan(u.spawnCount), () => {
        const i = u.spawnStart.add(k).mod(int(n))
        const s = float(k).add(u.seed)
        // A uniform point in the unit ball from three hashes.
        const dir = vec3(hash(s.mul(1.31)), hash(s.mul(2.77).add(5)), hash(s.mul(3.71).add(9)))
          .mul(2)
          .sub(1)
        const unit = dir.div(max(length(dir), 1e-4))
        const r = pow(hash(s.mul(5.13).add(13)), float(1 / 3)).mul(u.spawnRadius)
        const offset = unit.mul(r)
        pos.element(i).assign(vec4(u.spawnCentre.add(offset), u.spawnMass))
        // A little spin about the vertical so a burst swirls instead of just falling in.
        const swirl = vec3(offset.z.negate(), 0, offset.x).mul(0.6)
        vel.element(i).assign(vec4(u.spawnVelocity.add(swirl), u.spawnGroup))
        acc.element(i).assign(vec4(0))
      })
    })().compute(1)
  }

  private physics(p: Physics, dt: number) {
    const { u } = this
    u.G.value = p.G
    u.eps2.value = p.softening * p.softening
    u.dt.value = dt
    u.keep.value = Math.exp(-p.damping * dt)
    u.count.value = this.n
  }

  load(b: Bodies, p: Physics) {
    ;(this.pos.value.array as Float32Array).set(b.pos)
    this.pos.value.needsUpdate = true
    ;(this.vel.value.array as Float32Array).set(b.vel)
    this.vel.value.needsUpdate = true
    // Prime the accelerations: a force pass with no kick.
    this.physics(p, 0)
    void this.renderer.compute(this.forceKick)
  }

  advance(p: Physics, dt: number, steps: number) {
    this.physics(p, dt)
    for (let s = 0; s < steps; s++) {
      void this.renderer.compute(this.kickDrift)
      void this.renderer.compute(this.forceKick)
    }
  }

  spawn(s: Spawn, start: number, seed: number) {
    const { u } = this
    u.spawnStart.value = start
    u.spawnCount.value = s.count
    u.spawnCentre.value.set(s.x, s.y, s.z)
    u.spawnVelocity.value.set(s.vx, s.vy, s.vz)
    u.spawnRadius.value = s.radius
    u.spawnMass.value = s.mass
    u.spawnGroup.value = s.group
    u.seed.value = seed
    this.spawnKernel.count = s.count
    void this.renderer.compute(this.spawnKernel)
  }

  dispose() {
    for (const b of [this.pos, this.vel, this.acc]) (b.value as unknown as { dispose?: () => void }).dispose?.()
  }
}

class CpuSim implements Sim {
  readonly n: number
  readonly positionNode: Node<'vec4'>
  readonly velocityNode: Node<'vec4'>
  private bodies: Bodies
  private acc: Float32Array
  private posAttr: THREE.InstancedBufferAttribute
  private velAttr: THREE.InstancedBufferAttribute

  constructor(n: number) {
    this.n = n
    this.bodies = { n, pos: new Float32Array(n * 4), vel: new Float32Array(n * 4) }
    this.acc = new Float32Array(n * 3)
    this.posAttr = new THREE.InstancedBufferAttribute(this.bodies.pos, 4)
    this.velAttr = new THREE.InstancedBufferAttribute(this.bodies.vel, 4)
    this.posAttr.setUsage(THREE.DynamicDrawUsage)
    this.velAttr.setUsage(THREE.DynamicDrawUsage)
    this.positionNode = instancedBufferAttribute(this.posAttr, 'vec4') as unknown as Node<'vec4'>
    this.velocityNode = instancedBufferAttribute(this.velAttr, 'vec4') as unknown as Node<'vec4'>
  }

  private sync() {
    this.posAttr.needsUpdate = true
    this.velAttr.needsUpdate = true
  }

  load(b: Bodies, p: Physics) {
    this.bodies.pos.set(b.pos)
    this.bodies.vel.set(b.vel)
    accelerate(this.bodies, p, this.acc)
    this.sync()
  }

  advance(p: Physics, dt: number, steps: number) {
    for (let s = 0; s < steps; s++) step(this.bodies, this.acc, p, dt)
    this.sync()
  }

  spawn(s: Spawn, start: number, seed: number) {
    let r = seed * 9301 + 49297
    const rand = () => ((r = (r * 9301 + 49297) % 233280) / 233280) * 2 - 1
    const { pos, vel } = this.bodies
    for (let k = 0; k < s.count; k++) {
      const i = (start + k) % this.n
      let o: number[]
      do o = [rand(), rand(), rand()]
      while (o[0] ** 2 + o[1] ** 2 + o[2] ** 2 > 1)
      o = o.map((c) => c * s.radius)
      pos.set([s.x + o[0], s.y + o[1], s.z + o[2], s.mass], i * 4)
      vel.set([s.vx - o[2] * 0.6, s.vy, s.vz + o[0] * 0.6, s.group], i * 4)
      this.acc.fill(0, i * 3, i * 3 + 3)
    }
    this.sync()
  }

  dispose() {}
}

/**
 * The scene: the sim, its bodies drawn as additive glowing sprites into a half-float frame that
 * fades a little each frame (trails), then shown with a soft exposure curve. The camera orbits
 * with the right mouse button or two fingers; the left button and one finger are for flinging.
 */
export class NBodyApp {
  readonly renderer: THREE.WebGPURenderer
  readonly gpu: boolean
  private container: HTMLElement
  private scene = new THREE.Scene()
  private camera = new THREE.PerspectiveCamera(45, 1, 0.05, 500)
  private controls: OrbitControls
  private resize = new ResizeObserver(() => this.fit())
  private disposed = false
  private sim: Sim | null = null
  private sprites: THREE.Sprite | null = null
  private frameRT = new THREE.RenderTarget(1, 1, { type: THREE.HalfFloatType, depthBuffer: false })
  private fade: THREE.QuadMesh
  private display: THREE.QuadMesh
  private setup: PresetSetup | null = null
  private physics: Physics = { G: 1, softening: 0.05, damping: 0 }
  private dt = 0.01
  private look: Look = { trail: 0.8, pointSize: 1, colour: 'speed' }
  private spawnCursor = 0
  private spawnSeed = 1
  private orbiting = 0
  private clearNext = true
  private portrait = 1
  paused = false
  /** Simulated time since the last reset. */
  time = 0

  private u = {
    decay: uniform(0.8),
    exposure: uniform(1.4),
    size: uniform(0.03),
    massRef: uniform(1),
    speedRef: uniform(1),
    brightness: uniform(1),
    colourMode: uniform(0, 'int'),
  }

  constructor(container: HTMLElement, gpu: boolean) {
    this.container = container
    this.gpu = gpu
    this.renderer = new THREE.WebGPURenderer({ antialias: false, forceWebGL: !gpu })
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio, compactDevice() ? 1.5 : 2))
    this.renderer.autoClear = false
    this.renderer.toneMapping = THREE.NoToneMapping
    const canvas = this.renderer.domElement
    canvas.style.display = 'block'
    canvas.style.width = '100%'
    canvas.style.height = '100%'
    canvas.style.touchAction = 'none'
    container.appendChild(canvas)

    this.controls = new OrbitControls(this.camera, canvas)
    this.controls.enableDamping = true
    this.controls.dampingFactor = 0.08
    this.controls.enablePan = false
    // The left button and single touches belong to flinging.
    this.controls.mouseButtons = { LEFT: -1 as THREE.MOUSE, MIDDLE: THREE.MOUSE.DOLLY, RIGHT: THREE.MOUSE.ROTATE }
    this.controls.touches = { ONE: -1 as THREE.TOUCH, TWO: THREE.TOUCH.DOLLY_ROTATE }
    this.controls.addEventListener('start', () => this.orbiting++)
    this.controls.addEventListener('end', () => (this.orbiting = Math.max(0, this.orbiting - 1)))

    // Trails: multiply what's there by `decay` (a blend with zero source and source-alpha dest).
    const fade = new THREE.MeshBasicNodeMaterial({ transparent: true, depthTest: false, depthWrite: false })
    fade.colorNode = vec3(0)
    fade.opacityNode = this.u.decay
    fade.blending = THREE.CustomBlending
    fade.blendEquation = THREE.AddEquation
    fade.blendSrc = THREE.ZeroFactor
    fade.blendDst = THREE.SrcAlphaFactor
    fade.blendSrcAlpha = THREE.ZeroFactor
    fade.blendDstAlpha = THREE.SrcAlphaFactor
    this.fade = new THREE.QuadMesh(fade)

    const frame = texture(this.frameRT.texture) as unknown as Node<'vec4'>
    const show = new THREE.MeshBasicNodeMaterial()
    // A soft shoulder so dense cores glow white instead of clipping, plus a faint blue floor.
    const light = vec3(1).sub(exp(frame.rgb.mul(this.u.exposure).negate()))
    show.colorNode = vec4(light.add(vec3(0.0012, 0.0015, 0.003)), 1)
    show.toneMapped = false
    this.display = new THREE.QuadMesh(show)
  }

  async init() {
    await this.renderer.init()
    if (this.disposed) return
    this.resize.observe(this.container)
    this.fit()
    await this.renderer.setAnimationLoop(this.frame)
  }

  get backend(): 'webgpu' | 'webgl' {
    return (this.renderer.backend as { isWebGPUBackend?: boolean }).isWebGPUBackend ? 'webgpu' : 'webgl'
  }

  /** Start over with new bodies (rebuilding the buffers if the count changed). */
  load(bodies: Bodies, setup: PresetSetup, physics: Physics) {
    this.setup = setup
    this.physics = physics
    if (!this.sim || this.sim.n !== bodies.n) this.rebuild(bodies.n)
    this.sim!.load(bodies, physics)
    this.u.massRef.value = setup.mass
    this.u.speedRef.value = setup.speed
    this.u.brightness.value = Math.min(2.5, 1.6 * Math.sqrt(4000 / bodies.n))
    this.spawnCursor = setup.reserved
    this.time = 0
    this.clearNext = true
  }

  /** Point the camera at the preset's framing. */
  frame0(distance: number) {
    const el = (32 * Math.PI) / 180
    const d = distance * this.portrait
    this.camera.position.set(0, Math.sin(el) * d, Math.cos(el) * d)
    this.controls.target.set(0, 0, 0)
    this.controls.update()
    this.clearNext = true
  }

  setPhysics(p: Physics, dt: number) {
    this.physics = p
    this.dt = dt
  }

  setLook(l: Look) {
    this.look = l
    this.u.colourMode.value = COLOUR_MODES.indexOf(l.colour)
    this.u.size.value = 0.028 * l.pointSize
  }

  private rebuild(n: number) {
    if (this.sprites) {
      this.scene.remove(this.sprites)
      ;(this.sprites.material as THREE.Material).dispose()
    }
    this.sim?.dispose()
    const sim = this.gpu ? new GpuSim(this.renderer, n) : new CpuSim(n)
    this.sim = sim
    const { u } = this
    const m = new THREE.SpriteNodeMaterial({ transparent: true, depthWrite: false, blending: THREE.AdditiveBlending })
    const p = sim.positionNode
    const v = sim.velocityNode
    const mass = p.w
    m.positionNode = p.xyz
    // Bigger for heavier bodies (by volume), within limits; massless tracers at the small end.
    const rel = max(mass.div(u.massRef), 1e-6)
    m.scaleNode = u.size.mul(clamp(pow(rel, float(1 / 3)), 0.55, 14))
    const speed = length(v.xyz).div(u.speedRef)
    const t = clamp(speed.mul(0.6), 0, 1.4)
    // Speed: slow deep blue, through cyan and white, to fast amber.
    const bySpeed = mix(
      mix(vec3(0.12, 0.25, 1), vec3(0.3, 0.85, 1), smoothstep(0, 0.45, t)),
      mix(vec3(1, 0.95, 0.9), vec3(1, 0.55, 0.18), smoothstep(1, 1.4, t)),
      smoothstep(0.45, 1, t),
    )
    const lm = clamp(log(rel).mul(0.25).add(0.5), 0, 1)
    const byMass = mix(vec3(0.5, 0.35, 1), vec3(1, 0.75, 0.35), lm)
    const group = v.w
    const byGroup = select(
      group.lessThan(0.5),
      vec3(0.35, 0.6, 1),
      select(
        group.lessThan(1.5),
        vec3(1, 0.55, 0.28),
        select(group.lessThan(2.5), vec3(0.45, 1, 0.6), vec3(1, 0.4, 0.8)),
      ),
    )
    const mode = u.colourMode
    const colour = select(
      mode.equal(0),
      bySpeed,
      select(mode.equal(1), byMass, select(mode.equal(2), byGroup, vec3(0.95, 0.95, 1))),
    )
    // A bright core and a soft halo.
    const d = length(uv().sub(0.5)).mul(2)
    const glow: F = exp(d.mul(d).mul(-14))
      .add(exp(d.mul(d).mul(-3.5)).mul(0.22))
      .mul(float(1).sub(smoothstep(0.85, 1, d)))
    // Suns, cores and attractors glow warm white whatever the colour mode.
    const heavy = smoothstep(150, 2500, rel)
    m.colorNode = mix(colour, vec3(1, 0.86, 0.62).mul(1.6), heavy)
      .mul(glow)
      .mul(u.brightness)
    m.opacityNode = float(1)
    const sprites = new THREE.Sprite(m)
    sprites.count = n
    sprites.frustumCulled = false
    this.sprites = sprites
    this.scene.add(sprites)
  }

  /** Overwrite bodies with a spawn, cycling through the non-reserved slots. */
  spawn(s: Spawn) {
    if (!this.sim || !this.setup) return
    const n = this.sim.n
    const free = n - this.setup.reserved
    const count = Math.min(s.count, free)
    if (this.spawnCursor + count > n) this.spawnCursor = this.setup.reserved
    this.sim.spawn({ ...s, count }, this.spawnCursor, this.spawnSeed++ * 97.13)
    this.spawnCursor += count
  }

  /** Run `steps` steps now (pause/step and captures). */
  advance(steps: number) {
    if (!this.sim) return
    this.sim.advance(this.physics, this.dt, steps)
    this.time += this.dt * steps
  }

  /** World point under a screen point, on the plane through the target facing the camera. */
  worldAt(clientX: number, clientY: number) {
    const r = this.renderer.domElement.getBoundingClientRect()
    const ndc = new THREE.Vector2(((clientX - r.left) / r.width) * 2 - 1, -((clientY - r.top) / r.height) * 2 + 1)
    const ray = new THREE.Raycaster()
    ray.setFromCamera(ndc, this.camera)
    const normal = this.camera.getWorldDirection(new THREE.Vector3())
    const plane = new THREE.Plane().setFromNormalAndCoplanarPoint(normal, this.controls.target)
    return ray.ray.intersectPlane(plane, new THREE.Vector3())
  }

  private fit = () => {
    const w = this.container.clientWidth || 1
    const h = this.container.clientHeight || 1
    this.renderer.setSize(w, h, false)
    const pr = this.renderer.getPixelRatio()
    this.frameRT.setSize(Math.round(w * pr), Math.round(h * pr))
    this.camera.aspect = w / h
    // Tall screens get a wider lens, and `frame0` backs off so the scene's width still fits.
    const aspect = w / h
    this.camera.fov = aspect < 1 ? 60 : 45
    this.camera.updateProjectionMatrix()
    this.portrait = Math.max(1, 0.42 / (Math.tan((this.camera.fov * Math.PI) / 360) * aspect))
    this.clearNext = true
  }

  private frame = () => {
    if (this.disposed || !this.sim) return
    const { renderer } = this
    if (!this.paused) this.advance(SUBSTEPS)
    this.controls.update()
    // Orbiting smears trails across the screen; let them fade fast while it does.
    const decay = this.orbiting > 0 ? Math.min(this.look.trail, 0.55) : this.look.trail
    this.u.decay.value = this.clearNext ? 0 : decay
    this.clearNext = false
    renderer.setRenderTarget(this.frameRT)
    this.fade.render(renderer)
    renderer.render(this.scene, this.camera)
    renderer.setRenderTarget(null)
    this.display.render(renderer)
  }

  dispose() {
    this.disposed = true
    void this.renderer.setAnimationLoop(null)
    this.resize.disconnect()
    this.controls.dispose()
    this.sim?.dispose()
    this.frameRT.dispose()
    void this.renderer.dispose()
    this.renderer.domElement.remove()
  }
}
