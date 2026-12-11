import { DialRoot, useDialKitController, type DialConfig } from 'dialkit'
import { motion, useReducedMotion } from 'motion/react'
import { useEffect, useMemo, useRef, useState } from 'react'
import { compactDevice, NBodyApp, type Look } from './app.ts'
import { makePreset, type PresetName } from './nbody.ts'

const PRESET_LABELS: Record<PresetName, string> = {
  galaxies: 'galaxy collision',
  'figure-eight': 'figure-eight',
  planets: 'planetary system',
  cloud: 'cloud collapse',
}

/** Body counts: the GPU sums every pair on the GPU; the CPU fallback has to stay much smaller. */
function counts(gpu: boolean) {
  const phone = compactDevice()
  if (gpu) return phone ? { def: 2048, min: 256, max: 6144, step: 256 } : { def: 8192, min: 512, max: 16384, step: 512 }
  return phone ? { def: 400, min: 64, max: 1000, step: 16 } : { def: 800, min: 64, max: 1600, step: 16 }
}

/** Drag distance (world units) to launch speed. */
const FLING = 0.3

declare global {
  interface Window {
    nbody?: {
      app: NBodyApp
      ready: boolean
      set?: (path: string, value: number | string | boolean) => void
      preset?: (name: PresetName) => void
    }
  }
}

export function NBody({ gpu }: { gpu: boolean }) {
  const c = useMemo(() => counts(gpu), [gpu])
  const actions = useRef<(path: string) => void>(() => {})
  const dialConfig = useMemo(
    () =>
      ({
        physics: {
          G: [1, 0, 4, 0.01],
          // Plummer softening length.
          softening: [0.05, 0.001, 0.5, 0.001],
          // Per step; two steps run each frame.
          'time step': [0.012, 0.0005, 0.04, 0.0005],
          // Fraction of velocity lost per unit time.
          damping: [0, 0, 1, 0.005],
        },
        bodies: {
          count: [c.def, c.min, c.max, c.step],
          'mass spread': [0.4, 0, 2, 0.01],
          'initial spin': [1, 0, 2, 0.01],
        },
        look: {
          'trail length': [0.86, 0, 0.98, 0.01],
          'point size': [1, 0.2, 4, 0.05],
          'colour mode': { type: 'select', options: ['speed', 'mass', 'group', 'white'], default: 'speed' },
        },
        paused: false,
        step: { type: 'action' },
        reset: { type: 'action' },
      }) satisfies DialConfig,
    [c],
  )
  const dial = useDialKitController('day 008 · n-body', dialConfig, { onAction: (p) => actions.current(p) })
  const v = dial.values
  const reduced = useReducedMotion() ?? false
  const [preset, setPreset] = useState<PresetName>('galaxies')
  const [mode, setMode] = useState<'attractor' | 'burst'>('attractor')
  const [resets, setResets] = useState(0)
  const [backend, setBackend] = useState<'starting' | 'webgpu' | 'webgl' | 'failed'>('starting')
  const [time, setTime] = useState(0)

  const container = useRef<HTMLDivElement>(null)
  const app = useRef<NBodyApp | null>(null)
  const ready = backend === 'webgpu' || backend === 'webgl'
  useEffect(() => {
    const a = new NBodyApp(container.current!, gpu)
    app.current = a
    a.init().then(
      () => {
        setBackend(a.backend)
        window.nbody = { app: a, ready: true }
      },
      () => setBackend('failed'),
    )
    const tick = setInterval(() => setTime(a.time), 250)
    return () => {
      clearInterval(tick)
      a.dispose()
      app.current = null
    }
  }, [gpu])

  // Reduced motion: the same sim, running at a third of the speed.
  const timeScale = reduced ? 0.35 : 1
  const physics = { G: v.physics.G, softening: v.physics.softening, damping: v.physics.damping }

  // New bodies whenever the preset, count or initial conditions change (or on reset).
  const framed = useRef<PresetName | null>(null)
  const count = v.bodies.count
  const spread = v.bodies['mass spread']
  const spin = v.bodies['initial spin']
  useEffect(() => {
    const a = app.current
    if (!a || !ready) return
    const { bodies, setup } = makePreset(preset, count, { spin, massSpread: spread, seed: 7 + resets })
    a.load(bodies, setup, physics)
    if (framed.current !== preset) {
      framed.current = preset
      a.frame0(setup.distance)
    }
    // Physics comes from the dials, which the preset has just set; read them fresh below.
    // oxlint-disable-next-line react-hooks/exhaustive-deps
  }, [ready, preset, count, spread, spin, resets])

  useEffect(() => {
    app.current?.setPhysics(physics, v.physics['time step'] * timeScale)
  })
  const look: Look = {
    trail: v.look['trail length'],
    pointSize: v.look['point size'],
    colour: v.look['colour mode'] as Look['colour'],
  }
  useEffect(() => {
    app.current?.setLook(look)
  })
  useEffect(() => {
    if (app.current) app.current.paused = v.paused
  })

  useEffect(() => {
    actions.current = (path) => {
      if (path === 'step') app.current?.advance(2)
      if (path === 'reset') setResets((r) => r + 1)
    }
  }, [])

  useEffect(() => {
    if (!window.nbody) return
    window.nbody.set = (path, value) => dial.setValue(path, value)
    window.nbody.preset = (name) => choose(name)
  })

  const choose = (name: PresetName) => {
    const { setup } = makePreset(name, 16, { spin: 1, massSpread: 0 })
    dial.setValue('physics.G', setup.G)
    dial.setValue('physics.softening', setup.softening)
    dial.setValue('physics.time step', setup.dt)
    dial.setValue('physics.damping', 0)
    framed.current = null
    setPreset(name)
    setResets((r) => r + 1)
  }

  // Flinging: press to place, drag to aim, release to launch. Two fingers orbit instead.
  const [aim, setAim] = useState<{ x0: number; y0: number; x1: number; y1: number } | null>(null)
  const fling = useRef<{ id: number; x: number; y: number; world: { x: number; y: number; z: number } } | null>(null)
  const touches = useRef(new Set<number>())
  const onPointerDown = (e: React.PointerEvent) => {
    if (e.pointerType === 'touch') touches.current.add(e.pointerId)
    if (touches.current.size > 1 || (e.pointerType === 'mouse' && e.button !== 0)) {
      fling.current = null
      setAim(null)
      return
    }
    const w = app.current?.worldAt(e.clientX, e.clientY)
    if (!w) return
    fling.current = { id: e.pointerId, x: e.clientX, y: e.clientY, world: { x: w.x, y: w.y, z: w.z } }
    setAim({ x0: e.clientX, y0: e.clientY, x1: e.clientX, y1: e.clientY })
  }
  const onPointerMove = (e: React.PointerEvent) => {
    const f = fling.current
    if (f && f.id === e.pointerId) setAim({ x0: f.x, y0: f.y, x1: e.clientX, y1: e.clientY })
  }
  const onPointerUp = (e: React.PointerEvent) => {
    touches.current.delete(e.pointerId)
    const f = fling.current
    fling.current = null
    setAim(null)
    const a = app.current
    if (!f || f.id !== e.pointerId || !a) return
    const end = a.worldAt(e.clientX, e.clientY) ?? f.world
    const { setup } = makePreset(preset, 16, { spin: 1, massSpread: 0 })
    const scale = setup.distance / 15
    const burst = mode === 'burst'
    a.spawn({
      ...f.world,
      vx: (end.x - f.world.x) * FLING,
      vy: (end.y - f.world.y) * FLING,
      vz: (end.z - f.world.z) * FLING,
      count: burst ? Math.max(24, Math.min(1024, Math.round(count / 16))) : 1,
      radius: burst ? 0.4 * scale : 0,
      mass: burst
        ? preset === 'figure-eight'
          ? 0
          : (setup.totalMass * 0.15) / Math.max(24, Math.round(count / 16))
        : setup.totalMass * 0.5,
      group: 3,
    })
  }
  const onPointerCancel = (e: React.PointerEvent) => {
    touches.current.delete(e.pointerId)
    fling.current = null
    setAim(null)
  }

  const touch = typeof window !== 'undefined' && window.matchMedia('(pointer: coarse)').matches
  const pill =
    'pointer-events-auto whitespace-nowrap rounded-full border border-white/15 bg-black/40 px-3 py-2 font-mono text-[11px] text-white/80 backdrop-blur transition-colors hover:border-white/40 hover:text-white focus-visible:ring-2 focus-visible:ring-white/50 focus-visible:outline-none sm:py-1.5'
  const segment = (active: boolean) =>
    `relative rounded-full px-2.5 py-1.5 transition-colors sm:py-1 ${active ? 'text-black' : 'text-white/70 hover:text-white'}`

  return (
    <>
      <main className="fixed inset-0 overflow-hidden bg-black select-none">
        <div
          ref={container}
          className="absolute inset-0"
          onPointerDown={onPointerDown}
          onPointerMove={onPointerMove}
          onPointerUp={onPointerUp}
          onPointerCancel={onPointerCancel}
          onContextMenu={(e) => e.preventDefault()}
        />
        {aim && (
          <svg className="pointer-events-none absolute inset-0 h-full w-full">
            <line
              x1={aim.x0}
              y1={aim.y0}
              x2={aim.x1}
              y2={aim.y1}
              stroke="rgba(255,255,255,0.55)"
              strokeWidth={1.5}
              strokeDasharray="4 5"
            />
            <circle
              cx={aim.x0}
              cy={aim.y0}
              r={mode === 'attractor' ? 9 : 16}
              fill="none"
              stroke="rgba(255,180,120,0.9)"
              strokeWidth={1.5}
            />
          </svg>
        )}

        <div
          data-chrome
          className="pointer-events-none absolute top-4 left-4 max-w-[70vw] font-mono text-[11px] tracking-wide text-white/75 lg:top-auto lg:bottom-5 lg:left-5"
        >
          <a
            href={import.meta.env.BASE_URL}
            className="pointer-events-auto text-white/55 transition-colors hover:text-white"
          >
            everydays
          </a>
          <span className="text-white/35"> / </span>
          day 008 / n-body
          <div className="mt-1 text-white/45">
            {backend === 'starting' && 'starting…'}
            {backend === 'failed' && 'this browser cannot run WebGPU or WebGL 2'}
            {ready &&
              `${count.toLocaleString()} bodies · ${backend === 'webgpu' ? 'WebGPU compute' : 'CPU (no WebGPU)'} · t ${time.toFixed(1)}`}
            {v.paused && ' · paused'}
            {reduced && ' · slowed (reduced motion)'}
          </div>
        </div>

        <div
          data-chrome
          className="pointer-events-none absolute bottom-4 left-1/2 flex w-max max-w-[96vw] -translate-x-1/2 flex-col items-center gap-2 sm:bottom-5"
        >
          <div className="pointer-events-auto flex flex-wrap justify-center rounded-3xl border border-white/15 bg-black/40 p-0.5 font-mono text-[11px] backdrop-blur sm:rounded-full">
            {(Object.keys(PRESET_LABELS) as PresetName[]).map((name) => (
              <button
                key={name}
                type="button"
                aria-pressed={preset === name}
                onClick={() => choose(name)}
                className={segment(preset === name)}
              >
                {preset === name && (
                  <motion.span
                    layoutId="preset"
                    className="absolute inset-0 rounded-full bg-white/85"
                    transition={{ type: 'spring', stiffness: 500, damping: 36 }}
                  />
                )}
                <span className="relative">{PRESET_LABELS[name]}</span>
              </button>
            ))}
          </div>
          <div className="flex items-center gap-1.5 sm:gap-2">
            <div className="pointer-events-auto flex rounded-full border border-white/15 bg-black/40 p-0.5 font-mono text-[11px] backdrop-blur">
              {(['attractor', 'burst'] as const).map((m) => (
                <button
                  key={m}
                  type="button"
                  aria-pressed={mode === m}
                  onClick={() => setMode(m)}
                  className={segment(mode === m)}
                >
                  {mode === m && (
                    <motion.span
                      layoutId="mode"
                      className="absolute inset-0 rounded-full bg-white/85"
                      transition={{ type: 'spring', stiffness: 500, damping: 36 }}
                    />
                  )}
                  <span className="relative">{m}</span>
                </button>
              ))}
            </div>
            <button type="button" className={pill} onClick={() => dial.setValue('paused', !v.paused)}>
              {v.paused ? 'play' : 'pause'}
            </button>
            <button type="button" className={pill} onClick={() => setResets((r) => r + 1)}>
              reset
            </button>
          </div>
          <p className="font-mono text-[10px] text-white/40">
            {touch
              ? `tap to drop ${mode === 'attractor' ? 'an attractor' : 'a burst'} · drag to fling · two fingers orbit and zoom`
              : `click to drop ${mode === 'attractor' ? 'an attractor' : 'a burst'} · drag to fling · right-drag orbits · scroll zooms`}
          </p>
        </div>
      </main>
      <DialRoot
        position="top-right"
        theme="dark"
        defaultOpen={typeof window === 'undefined' || window.innerWidth >= 640}
        productionEnabled
      />
    </>
  )
}
