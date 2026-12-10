import {
  attribute,
  clamp,
  cos,
  cross,
  dot,
  exp,
  float,
  Fn,
  length,
  Loop,
  max,
  mix,
  mx_noise_float,
  normalize,
  normalWorld,
  positionWorld,
  pow,
  select,
  sin,
  smoothstep,
  uniform,
  uniformArray,
  varyingProperty,
  vec2,
  vec3,
} from 'three/tsl'
import * as THREE from 'three/webgpu'
import type { Node } from 'three/webgpu'
import { GUST_BOW, GUST_BOW_K, GUST_K, MAX_BEND, pushStrength, WAVES, dirOf, type WindParams } from './wind.ts'

export type GrassParams = WindParams & {
  /** Blade height, world units. */
  height: number
  /** Blades, thousands. */
  blades: number
  stiffness: number
  base: string
  tip: string
  hueVariation: number
  /** Sun azimuth, degrees. */
  lightAngle: number
  pushRadius: number
  /** Scales the per-blade flutter (reduced motion calms it). */
  flutter: number
  sun: string
  sky: string
}

/** Side of the square field, world units. */
export const FIELD = 16
/** The classic isometric elevation: the camera looks down the cube diagonal. */
const ISO_ELEVATION = Math.atan(1 / Math.SQRT2)
const SUN_ELEVATION = (32 * Math.PI) / 180
/** Trail of push points the cursor leaves through the grass. */
const TRAIL = 12

export const compactDevice = () => typeof screen !== 'undefined' && Math.min(screen.width, screen.height) < 600
export const maxBlades = () => (compactDevice() ? 48 : 160)
export const defaultBlades = () => (compactDevice() ? 18 : 80)

type F = Node<'float'>
type V2 = Node<'vec2'>

export class GrassApp {
  readonly renderer: THREE.WebGPURenderer
  private scene = new THREE.Scene()
  private camera = new THREE.OrthographicCamera(-1, 1, 1, -1, 0.1, 200)
  private container: HTMLElement
  private params: GrassParams
  private blades!: THREE.Mesh
  private geometry!: THREE.InstancedBufferGeometry
  private resize = new ResizeObserver(() => this.fit())
  private disposed = false
  private last = 0
  /** Wind time, scroll and swirl phase are integrated so dial changes never make the field jump. */
  private time = 0
  private scroll = new THREE.Vector2()
  private tau = 0
  paused = false

  /** Camera: yaw around the vertical axis (radians) and orthographic zoom. */
  private yaw = Math.PI / 4
  private yawVelocity = 0
  private zoom = 1
  private zoomTarget = 1

  private trail = Array.from({ length: TRAIL }, () => ({ x: 0, z: 0, age: 99, live: false }))
  private head = -1
  private hover: { x: number; z: number } | null = null

  private u = {
    time: uniform(0),
    scroll: uniform(new THREE.Vector2()),
    tau: uniform(0),
    dir: uniform(new THREE.Vector2(1, 0)),
    strength: uniform(0),
    gusts: uniform(0),
    vorticity: uniform(0),
    curlScale: uniform(0.2),
    stiffness: uniform(1),
    height: uniform(1),
    width: uniform(0.05),
    flutter: uniform(1),
    base: uniform(new THREE.Color()),
    tip: uniform(new THREE.Color()),
    hueVariation: uniform(0),
    sunDir: uniform(new THREE.Vector3(0, 1, 0)),
    sunColor: uniform(new THREE.Color()),
    skyColor: uniform(new THREE.Color()),
    viewDir: uniform(new THREE.Vector3(0, 1, 0)),
    pushRadius: uniform(1),
    trail: uniformArray(
      Array.from({ length: TRAIL }, () => new THREE.Vector4()),
      'vec4',
    ),
  }

  constructor(container: HTMLElement, params: GrassParams) {
    this.container = container
    this.params = params
    this.renderer = new THREE.WebGPURenderer({ antialias: true, alpha: true })
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio, compactDevice() ? 1.5 : 2))
    this.renderer.setClearColor(0x000000, 0)
    this.renderer.toneMapping = THREE.NeutralToneMapping
    const canvas = this.renderer.domElement
    canvas.style.display = 'block'
    canvas.style.width = '100%'
    canvas.style.height = '100%'
    canvas.style.touchAction = 'none'
    container.appendChild(canvas)
  }

  /** Resolves with the backend in use: WebGPU, or WebGL 2 where WebGPU is missing. */
  async init(): Promise<'webgpu' | 'webgl'> {
    await this.renderer.init()
    const backend = (this.renderer.backend as { isWebGPUBackend?: boolean }).isWebGPUBackend ? 'webgpu' : 'webgl'
    if (this.disposed) return backend
    this.scene.add(this.makeGround())
    this.blades = this.makeBlades()
    this.scene.add(this.blades)
    this.apply(this.params)
    this.resize.observe(this.container)
    this.fit()
    this.bindInput()
    this.last = performance.now()
    await this.renderer.setAnimationLoop(this.frame)
    return backend
  }

  private makeBlades() {
    const capacity = maxBlades() * 1000
    const segments = compactDevice() ? 4 : 6
    const g = new THREE.InstancedBufferGeometry()
    // Per vertex: fraction up the blade and side (-1, 1; 0 at the tip).
    const blade: number[] = []
    for (let j = 0; j < segments; j++) blade.push(j / segments, -1, j / segments, 1)
    blade.push(1, 0)
    const index: number[] = []
    for (let j = 0; j < segments - 1; j++) {
      const a = 2 * j
      index.push(a, a + 1, a + 2, a + 2, a + 1, a + 3)
    }
    index.push(2 * (segments - 1), 2 * (segments - 1) + 1, 2 * segments)
    g.setAttribute('position', new THREE.Float32BufferAttribute(new Float32Array((blade.length / 2) * 3), 3))
    g.setAttribute('blade', new THREE.Float32BufferAttribute(blade, 2))
    g.setIndex(index)
    // Per blade: root (x, z), height factor and flutter phase; then yaw, lean, lean direction, hue.
    // Uniform random positions, so the first N blades are an even field at any count.
    const root = new Float32Array(capacity * 4)
    const shape = new Float32Array(capacity * 4)
    let seed = 12345
    const rand = () => ((seed = (seed * 16807) % 2147483647) - 1) / 2147483646
    for (let i = 0; i < capacity; i++) {
      const x = (rand() - 0.5) * FIELD * 0.985
      const z = (rand() - 0.5) * FIELD * 0.985
      // Taller and shorter patches across the field.
      const patch = 0.82 + 0.36 * (0.5 + 0.5 * Math.sin(x * 0.37 + 1.1) * Math.sin(z * 0.29 + 0.4))
      root.set([x, z, patch * (0.6 + 0.6 * rand()), rand()], i * 4)
      // Hue: per-blade jitter on top of broad drier and lusher patches.
      const dry = Math.sin(x * 0.21 + 2.3) * Math.cos(z * 0.17 - 0.6) + 0.5 * Math.sin((x + z) * 0.43)
      const hue = Math.min(1, Math.max(0, 0.5 + 0.55 * (rand() - 0.5) + 0.3 * dry))
      shape.set([rand() * Math.PI * 2, 0.1 + 0.3 * rand(), rand() * Math.PI * 2, hue], i * 4)
    }
    g.setAttribute('root', new THREE.InstancedBufferAttribute(root, 4))
    g.setAttribute('shape', new THREE.InstancedBufferAttribute(shape, 4))
    g.instanceCount = defaultBlades() * 1000
    this.geometry = g

    const { u } = this
    const vNormal = varyingProperty('vec3', 'vNormal')
    const vUp = varyingProperty('float', 'vUp')
    const vHue = varyingProperty('float', 'vHue')
    const vGust = varyingProperty('float', 'vGust')
    const vBend = varyingProperty('float', 'vBend')

    /** Mirrors `windAt` in wind.ts, with the scroll and swirl phase integrated on the CPU. */
    const wind = (p: V2) => {
      const q = p.sub(u.scroll)
      const along = dot(q, u.dir)
      const across = q.y.mul(u.dir.x).sub(q.x.mul(u.dir.y))
      const s = sin(along.mul(GUST_K).add(sin(across.mul(GUST_BOW_K)).mul(GUST_BOW)))
        .mul(0.5)
        .add(0.5)
      const s2 = s.mul(s)
      const gust = s2.mul(s2)
      const g = gust.mul(u.gusts).mul(1.6).add(1)
      const w = q.mul(u.curlScale)
      let gx: F = float(0)
      let gz: F = float(0)
      for (const [angle, k, freq, phase, amp] of WAVES) {
        const ux = Math.cos(angle) * k
        const uz = Math.sin(angle) * k
        const c = cos(w.x.mul(ux).add(w.y.mul(uz)).add(u.tau.mul(freq)).add(phase)).mul(amp)
        gx = gx.add(c.mul(ux))
        gz = gz.add(c.mul(uz))
      }
      const swirl = u.vorticity.mul(0.8).mul(g.mul(0.6).add(0.4))
      const flow = vec2(
        u.dir.x.mul(u.strength).mul(g).add(swirl.mul(gz)),
        u.dir.y.mul(u.strength).mul(g).sub(swirl.mul(gx)),
      )
      return { flow, gust }
    }

    const position = Fn(() => {
      const r = attribute('root', 'vec4')
      const sh = attribute('shape', 'vec4')
      const b = attribute('blade', 'vec2')
      const p = r.xy
      const v = b.x
      const h = u.height.mul(r.z)
      const across = vec2(cos(sh.x), sin(sh.x))
      const { flow, gust } = wind(p)
      const speed = length(flow)
      const windDir = flow.div(max(speed, 1e-4))
      const phiWind = float(MAX_BEND).mul(float(1).sub(exp(speed.negate().div(max(u.stiffness, 1e-3)))))
      // Each blade flutters at its own rate and phase, more in stronger wind.
      const flutter = sin(u.time.mul(r.z.mul(-3).add(9)).add(r.w.mul(6.283)))
        .mul(0.07)
        .mul(speed.add(0.25))
        .mul(u.flutter)
      const bend = vec2(cos(sh.z), sin(sh.z))
        .mul(sh.y)
        .add(windDir.mul(phiWind.add(flutter)))
        .toVar()
      // The cursor's trail pushes blades away from it; each point springs back on the CPU side.
      Loop(TRAIL, ({ i }) => {
        const t = u.trail.element(i) as unknown as Node<'vec4'>
        const d = p.sub(t.xy)
        const dist = length(d)
        const f = smoothstep(1, 0, dist.div(max(u.pushRadius, 1e-3)))
        bend.addAssign(d.div(max(dist, 1e-3)).mul(f.mul(t.z).mul(1.4)))
      })
      const phiRaw = length(bend)
      const phi = clamp(phiRaw, 1e-3, 1.5)
      const dir = bend.div(max(phiRaw, 1e-4))
      // A circular arc of total angle Φ keeps the blade's length (see arcPoint).
      const radius = h.div(phi)
      const side = radius.mul(float(1).sub(cos(phi.mul(v))))
      const up = radius.mul(sin(phi.mul(v)))
      const halfWidth = u.width.mul(0.5).mul(pow(float(1).sub(v), 0.6))
      const xz = p.add(dir.mul(side)).add(across.mul(b.y).mul(halfWidth))
      const tangent = vec3(dir.x.mul(sin(phi.mul(v))), cos(phi.mul(v)), dir.y.mul(sin(phi.mul(v))))
      const a3 = vec3(across.x, 0, across.y)
      // Rounded across its width so it doesn't light like a flat card.
      vNormal.assign(normalize(cross(a3, tangent)).add(a3.mul(b.y).mul(0.45)))
      vUp.assign(v)
      vHue.assign(sh.w)
      vGust.assign(gust)
      vBend.assign(phi)
      return vec3(xz.x, up.sub(0.02), xz.y)
    })()

    const material = new THREE.MeshBasicNodeMaterial({ side: THREE.DoubleSide })
    material.positionNode = position
    material.colorNode = Fn(() => {
      const V = u.viewDir
      const L = u.sunDir
      const n0 = normalize(vNormal)
      const n = select(dot(n0, V).lessThan(0), n0.negate(), n0)
      const v = vUp
      // Hue variation: rotate the colour about the grey axis.
      const angle = vHue
        .sub(0.5)
        .mul(u.hueVariation)
        .mul(Math.PI * 2)
      const k = vec3(0.57735)
      const rot = (c: Node<'vec3'>) =>
        c
          .mul(cos(angle))
          .add(cross(k, c).mul(sin(angle)))
          .add(k.mul(dot(k, c)).mul(float(1).sub(cos(angle))))
      const base = rot(mix(u.base, u.tip, smoothstep(0, 1, v)))
      const tip = rot(u.tip as unknown as Node<'vec3'>)
      const ao = mix(float(0.28), float(1), pow(v, 0.75))
      const lambert = clamp(dot(n, L).mul(0.8).add(0.2), 0, 1)
      // Sun shining through the blades toward the camera, strongest at the thin tips.
      const through = pow(max(dot(V.negate(), L), 0), 3)
        .mul(0.7)
        .add(max(dot(n.negate(), L), 0).mul(0.35))
        .mul(v)
      const spec = pow(max(dot(n, normalize(L.add(V))), 0), 28)
        .mul(v.mul(v))
        .mul(0.55)
      const lit = base
        .mul(u.skyColor.mul(0.42).add(u.sunColor.mul(lambert).mul(0.95)))
        .mul(ao)
        .add(tip.mul(u.sunColor).mul(through))
        .add(u.sunColor.mul(spec))
      // Bowed blades show their paler, glossier sides: that sheen is how wind waves read in a
      // real field, and gust fronts carry it across.
      const bowed = smoothstep(0.25, 1.15, vBend)
      const sheen = bowed.mul(0.45).add(vGust.mul(0.25)).mul(v)
      // In a lull blades stand up and the eye sees down into the darker grass.
      const depth = mix(float(0.66), float(1.14), bowed.mul(0.6).add(vGust.mul(0.4)))
      return lit.mul(depth).add(tip.mul(u.sunColor).mul(sheen))
    })()

    const mesh = new THREE.Mesh(g, material)
    mesh.frustumCulled = false
    return mesh
  }

  /** The field sits on a slab of soil, like a diorama tile. */
  private makeGround() {
    const depth = 1.1
    const geometry = new THREE.BoxGeometry(FIELD, depth, FIELD)
    geometry.translate(0, -depth / 2, 0)
    const material = new THREE.MeshBasicNodeMaterial()
    const { u } = this
    material.colorNode = Fn(() => {
      const nrm = normalWorld
      const top = smoothstep(0.5, 0.9, nrm.y)
      const grain = mx_noise_float(positionWorld.mul(3.1)).mul(0.5).add(0.5)
      const soilBands = sin(positionWorld.y.mul(23).add(mx_noise_float(positionWorld.mul(1.7)).mul(3)))
        .mul(0.5)
        .add(0.5)
      const soil = mix(vec3(0.16, 0.1, 0.06), vec3(0.24, 0.16, 0.1), soilBands.mul(0.6).add(grain.mul(0.4)))
      const floor = u.base.mul(0.35).mul(grain.mul(0.5).add(0.6))
      const albedo = mix(soil, floor, top)
      const light = clamp(dot(nrm, u.sunDir).mul(0.5).add(0.55), 0.25, 1)
      return albedo.mul(u.skyColor.mul(0.35).add(u.sunColor.mul(light).mul(0.75)))
    })()
    return new THREE.Mesh(geometry, material)
  }

  setParams(p: GrassParams) {
    this.apply(p)
  }

  private apply(p: GrassParams) {
    this.params = p
    const { u } = this
    const [dx, dz] = dirOf(p.direction)
    u.dir.value.set(dx, dz)
    u.strength.value = p.strength
    u.gusts.value = p.gusts
    u.vorticity.value = p.vorticity
    u.curlScale.value = p.curlScale
    u.stiffness.value = p.stiffness
    u.height.value = p.height
    u.flutter.value = p.flutter
    u.base.value.set(p.base)
    u.tip.value.set(p.tip)
    u.hueVariation.value = p.hueVariation
    u.sunColor.value.set(p.sun)
    u.skyColor.value.set(p.sky)
    u.pushRadius.value = p.pushRadius
    const az = (p.lightAngle * Math.PI) / 180
    u.sunDir.value
      .set(Math.cos(az) * Math.cos(SUN_ELEVATION), Math.sin(SUN_ELEVATION), Math.sin(az) * Math.cos(SUN_ELEVATION))
      .normalize()
    if (this.geometry) {
      const count = Math.round(Math.min(maxBlades(), Math.max(1, p.blades)) * 1000)
      this.geometry.instanceCount = count
      // Wider blades when there are fewer, so the field stays covered.
      u.width.value = Math.min(0.13, Math.max(0.035, 0.05 * Math.sqrt(80_000 / count)))
    }
  }

  // Camera: orthographic at the isometric elevation, orbiting about the vertical axis.
  private fit = () => {
    const w = this.container.clientWidth || 1
    const h = this.container.clientHeight || 1
    this.renderer.setSize(w, h, false)
    const aspect = w / h
    // The tile's diagonal is √2·FIELD wide on screen; leave room for the blades above it.
    const half = Math.max(FIELD * 0.45 + 1.2, (FIELD * 0.62) / aspect)
    Object.assign(this.camera, { left: -half * aspect, right: half * aspect, top: half, bottom: -half })
    this.camera.updateProjectionMatrix()
  }

  private placeCamera() {
    const d = 40
    const c = this.camera
    c.position.set(
      Math.sin(this.yaw) * Math.cos(ISO_ELEVATION) * d,
      Math.sin(ISO_ELEVATION) * d,
      Math.cos(this.yaw) * Math.cos(ISO_ELEVATION) * d,
    )
    c.lookAt(0, 0.35, 0)
    c.zoom = this.zoom
    c.updateProjectionMatrix()
    c.getWorldDirection(this.u.viewDir.value).negate()
  }

  // Input: hover (or one finger) pushes grass; drag orbits; wheel or pinch zooms; two fingers orbit.
  private pointers = new Map<number, { x: number; y: number; type: string; dragged: boolean; down: boolean }>()
  private raycaster = new THREE.Raycaster()
  private plane = new THREE.Plane(new THREE.Vector3(0, 1, 0), 0)
  private pinch = 0

  /** Camera state, for tests. */
  get view() {
    return {
      yaw: this.yaw,
      zoom: this.zoomTarget,
      pushing: this.hover !== null,
      trail: this.trail.filter((t) => t.live).length,
    }
  }

  private bindInput() {
    const el = this.renderer.domElement
    el.addEventListener('pointerdown', this.onDown)
    el.addEventListener('pointermove', this.onMove)
    el.addEventListener('pointerup', this.onUp)
    el.addEventListener('pointercancel', this.onUp)
    el.addEventListener('pointerleave', this.onLeave)
    el.addEventListener('wheel', this.onWheel, { passive: false })
  }

  private groundAt(clientX: number, clientY: number) {
    const r = this.renderer.domElement.getBoundingClientRect()
    const ndc = new THREE.Vector2(((clientX - r.left) / r.width) * 2 - 1, -((clientY - r.top) / r.height) * 2 + 1)
    this.raycaster.setFromCamera(ndc, this.camera)
    // Aim at mid-blade height: that is where the eye sees the grass it's pointing at.
    this.plane.constant = -this.params.height * 0.5
    const hit = this.raycaster.ray.intersectPlane(this.plane, new THREE.Vector3())
    if (!hit || Math.abs(hit.x) > FIELD / 2 + 1 || Math.abs(hit.z) > FIELD / 2 + 1) return null
    return { x: hit.x, z: hit.z }
  }

  /** Push the grass at a screen point (also used by the OG capture). */
  push(clientX: number, clientY: number) {
    const g = this.groundAt(clientX, clientY)
    this.hover = g
    if (!g) return
    const radius = Math.max(this.params.pushRadius, 0.05)
    const head = this.head >= 0 ? this.trail[this.head] : null
    if (head && head.live && Math.hypot(head.x - g.x, head.z - g.z) < radius * 0.3) return
    this.head = (this.head + 1) % TRAIL
    Object.assign(this.trail[this.head], { x: g.x, z: g.z, age: 0, live: true })
  }

  release() {
    this.hover = null
  }

  private onDown = (e: PointerEvent) => {
    this.renderer.domElement.setPointerCapture(e.pointerId)
    this.pointers.set(e.pointerId, { x: e.clientX, y: e.clientY, type: e.pointerType, dragged: false, down: true })
    if (e.pointerType !== 'mouse' && this.pointers.size === 1) this.push(e.clientX, e.clientY)
    if (this.pointers.size === 2) {
      const [a, b] = [...this.pointers.values()]
      this.pinch = Math.hypot(a.x - b.x, a.y - b.y)
      this.release()
    }
  }

  private onMove = (e: PointerEvent) => {
    const p = this.pointers.get(e.pointerId)
    if (!p) {
      if (e.pointerType === 'mouse') this.push(e.clientX, e.clientY)
      return
    }
    const dx = e.clientX - p.x
    const touches = [...this.pointers.values()].filter((q) => q.type !== 'mouse')
    if (p.type === 'mouse') {
      if (Math.abs(dx) + Math.abs(e.clientY - p.y) > 2) p.dragged = true
      if (p.dragged) this.orbit(dx)
      else this.push(e.clientX, e.clientY)
    } else if (touches.length >= 2) {
      // Two fingers: their average sideways motion orbits, their spread zooms.
      this.orbit(dx / touches.length)
      p.x = e.clientX
      p.y = e.clientY
      const [a, b] = touches
      const spread = Math.hypot(a.x - b.x, a.y - b.y)
      if (this.pinch > 0) this.zoomTarget = clampZoom(this.zoomTarget * (spread / this.pinch))
      this.pinch = spread
      return
    } else {
      this.push(e.clientX, e.clientY)
    }
    p.x = e.clientX
    p.y = e.clientY
  }

  private onUp = (e: PointerEvent) => {
    const p = this.pointers.get(e.pointerId)
    this.pointers.delete(e.pointerId)
    if (p && p.type !== 'mouse') this.release()
    if (this.pointers.size < 2) this.pinch = 0
  }

  private onLeave = (e: PointerEvent) => {
    if (e.pointerType === 'mouse' && !this.pointers.has(e.pointerId)) this.release()
  }

  private onWheel = (e: WheelEvent) => {
    e.preventDefault()
    this.zoomTarget = clampZoom(this.zoomTarget * Math.exp(-e.deltaY * 0.0015))
  }

  private orbit(dxPixels: number) {
    const w = this.container.clientWidth || 1
    const turn = (dxPixels / w) * Math.PI * 1.4
    this.yaw -= turn
    this.yawVelocity = -turn * 60
  }

  /** Rotate by a quarter turn (the on-screen buttons). */
  turn(quarters: number) {
    this.yawVelocity += quarters * 9
  }

  private frame = () => {
    const now = performance.now()
    const dt = Math.min(0.05, (now - this.last) / 1000)
    this.last = now
    if (!this.paused) this.step(dt)
    // Orbit inertia and smooth zoom.
    const dragging = [...this.pointers.values()].some((q) => q.dragged || q.type !== 'mouse')
    if (!dragging) this.yaw += this.yawVelocity * dt
    this.yawVelocity *= Math.exp(-dt * 4)
    this.zoom += (this.zoomTarget - this.zoom) * (1 - Math.exp(-dt * 12))
    this.placeCamera()
    this.renderer.render(this.scene, this.camera)
  }

  /** Advance the wind by `dt` seconds (also used to pose the OG capture). */
  step(dt: number) {
    const p = this.params
    const { u } = this
    this.time += dt
    const [dx, dz] = dirOf(p.direction)
    this.scroll.x += dx * p.speed * dt
    this.scroll.y += dz * p.speed * dt
    this.tau += p.turbulence * dt
    u.time.value = this.time
    u.scroll.value.copy(this.scroll)
    u.tau.value = this.tau
    // The newest trail point stays pressed while the pointer is on it; the rest spring back.
    this.trail.forEach((t, i) => {
      const held = i === this.head && this.hover !== null
      if (!held) t.age += dt
      if (t.age > 3) t.live = false
      ;(u.trail.array[i] as THREE.Vector4).set(t.x, t.z, t.live ? (held ? 1 : pushStrength(t.age)) : 0, 0)
    })
  }

  dispose() {
    this.disposed = true
    void this.renderer.setAnimationLoop(null)
    this.resize.disconnect()
    const el = this.renderer.domElement
    el.removeEventListener('pointerdown', this.onDown)
    el.removeEventListener('pointermove', this.onMove)
    el.removeEventListener('pointerup', this.onUp)
    el.removeEventListener('pointercancel', this.onUp)
    el.removeEventListener('pointerleave', this.onLeave)
    el.removeEventListener('wheel', this.onWheel)
    void this.renderer.dispose()
    el.remove()
  }
}

const clampZoom = (z: number) => Math.min(4, Math.max(0.55, z))
