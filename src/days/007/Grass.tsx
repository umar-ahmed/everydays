import { DialRoot, useDialKitController, type DialConfig } from 'dialkit'
import { motion, useReducedMotion } from 'motion/react'
import { useEffect, useRef, useState } from 'react'
import { defaultBlades, GrassApp, maxBlades, type GrassParams } from './grass.ts'

type Preset = {
  label: string
  values: Record<string, number | string>
  /** Not dials: the light and the sky behind the tile. */
  sun: string
  sky: string
  backdrop: string
}

const PRESETS: Record<string, Preset> = {
  meadow: {
    label: 'breezy meadow',
    values: {
      'wind.strength': 0.55,
      'wind.speed': 1.6,
      'wind.gusts': 0.7,
      'wind.vorticity': 0.5,
      'wind.curl scale': 0.16,
      'wind.turbulence': 0.6,
      'grass.stiffness': 1,
      'colour.base': '#27401a',
      'colour.tip': '#b8d465',
      'colour.hue variation': 0.08,
      'colour.light angle': 35,
    },
    sun: '#fff1d6',
    sky: '#9cc4e8',
    backdrop: 'radial-gradient(120% 90% at 50% 20%, #d9ecf2 0%, #a9cbd9 45%, #6f93a6 100%)',
  },
  storm: {
    label: 'storm',
    values: {
      'wind.strength': 1.5,
      'wind.speed': 4.2,
      'wind.gusts': 1.6,
      'wind.vorticity': 1.4,
      'wind.curl scale': 0.24,
      'wind.turbulence': 1.8,
      'grass.stiffness': 1.1,
      'colour.base': '#1a2a1d',
      'colour.tip': '#86a377',
      'colour.hue variation': 0.05,
      'colour.light angle': -70,
    },
    sun: '#c9d6e6',
    sky: '#5d6f80',
    backdrop: 'radial-gradient(120% 90% at 50% 20%, #8693a0 0%, #4c5866 50%, #262d36 100%)',
  },
  golden: {
    label: 'golden hour',
    values: {
      'wind.strength': 0.4,
      'wind.speed': 1.1,
      'wind.gusts': 0.55,
      'wind.vorticity': 0.4,
      'wind.curl scale': 0.14,
      'wind.turbulence': 0.45,
      'grass.stiffness': 0.9,
      'colour.base': '#3a3414',
      'colour.tip': '#f2c35c',
      'colour.hue variation': 0.06,
      'colour.light angle': 200,
    },
    sun: '#ffc27a',
    sky: '#d68f6a',
    backdrop: 'radial-gradient(120% 90% at 50% 15%, #ffd9a0 0%, #e7976b 45%, #7d4a52 100%)',
  },
}

const dialConfig = {
  wind: {
    strength: [0.55, 0, 2, 0.01],
    // Degrees, the way the wind blows.
    direction: [30, -180, 180, 1],
    // World units per second the gusts and swirls travel.
    speed: [1.6, 0, 6, 0.05],
    gusts: [0.7, 0, 2, 0.01],
    vorticity: [0.5, 0, 2, 0.01],
    // Spatial frequency of the swirls, per world unit.
    'curl scale': [0.16, 0.03, 0.6, 0.005],
    // How fast the swirls change shape.
    turbulence: [0.6, 0, 3, 0.01],
  },
  grass: {
    height: [1.5, 0.3, 3, 0.01],
    // Thousands of blades.
    blades: [defaultBlades(), 4, maxBlades(), 1],
    stiffness: [1, 0.2, 3, 0.01],
    'push radius': [1.3, 0, 4, 0.05],
  },
  colour: {
    base: { type: 'color', default: '#27401a' },
    tip: { type: 'color', default: '#b8d465' },
    'hue variation': [0.08, 0, 0.35, 0.005],
    // Sun azimuth, degrees.
    'light angle': [35, -180, 180, 1],
  },
} satisfies DialConfig

declare global {
  interface Window {
    grass?: { app: GrassApp; backend: string }
  }
}

export function Grass() {
  const dial = useDialKitController('day 007 · tall grass', dialConfig)
  const v = dial.values
  const reduced = useReducedMotion() ?? false
  const [preset, setPreset] = useState<keyof typeof PRESETS>('meadow')
  const look = PRESETS[preset]
  // Reduced motion: a calm breeze, slower travel, no flutter.
  const calm = reduced ? { speed: 0.35, gusts: 0.3, turbulence: 0.35, flutter: 0.2 } : null
  const params: GrassParams = {
    strength: v.wind.strength * (reduced ? 0.6 : 1),
    direction: v.wind.direction,
    speed: v.wind.speed * (calm?.speed ?? 1),
    gusts: v.wind.gusts * (calm?.gusts ?? 1),
    vorticity: v.wind.vorticity,
    curlScale: v.wind['curl scale'],
    turbulence: v.wind.turbulence * (calm?.turbulence ?? 1),
    height: v.grass.height,
    blades: v.grass.blades,
    stiffness: v.grass.stiffness,
    pushRadius: v.grass['push radius'],
    base: v.colour.base,
    tip: v.colour.tip,
    hueVariation: v.colour['hue variation'],
    lightAngle: v.colour['light angle'],
    flutter: calm?.flutter ?? 1,
    sun: look.sun,
    sky: look.sky,
  }

  const container = useRef<HTMLDivElement>(null)
  const app = useRef<GrassApp | null>(null)
  const latest = useRef(params)
  const [backend, setBackend] = useState<'webgpu' | 'webgl' | 'starting' | 'failed'>('starting')
  useEffect(() => {
    latest.current = params
    app.current?.setParams(params)
  })
  useEffect(() => {
    const a = new GrassApp(container.current!, latest.current)
    app.current = a
    a.init().then(
      (b) => {
        setBackend(b)
        window.grass = { app: a, backend: b }
      },
      () => setBackend('failed'),
    )
    return () => {
      a.dispose()
      app.current = null
    }
  }, [])

  const applyPreset = (key: keyof typeof PRESETS) => {
    setPreset(key)
    for (const [path, value] of Object.entries(PRESETS[key].values)) dial.setValue(path, value)
  }

  const touch = typeof window !== 'undefined' && window.matchMedia('(pointer: coarse)').matches
  const pill =
    'pointer-events-auto whitespace-nowrap rounded-full border border-white/20 bg-black/30 px-3 py-2 font-mono text-[11px] text-white/85 backdrop-blur transition-colors hover:border-white/45 hover:text-white focus-visible:ring-2 focus-visible:ring-white/50 focus-visible:outline-none sm:py-1.5'

  return (
    <>
      <motion.main
        className="fixed inset-0 overflow-hidden select-none"
        animate={{ background: look.backdrop }}
        transition={{ duration: reduced ? 0 : 0.8 }}
      >
        <div ref={container} className="absolute inset-0" />

        <div
          data-chrome
          className="pointer-events-none absolute top-4 left-4 max-w-[70vw] font-mono text-[11px] tracking-wide lg:top-auto lg:bottom-5 lg:left-5"
          style={{ color: preset === 'meadow' ? 'rgba(10,25,30,0.75)' : 'rgba(255,255,255,0.8)' }}
        >
          <a
            href={import.meta.env.BASE_URL}
            className="pointer-events-auto opacity-70 transition-opacity hover:opacity-100"
          >
            everydays
          </a>
          <span className="opacity-50"> / </span>
          day 007 / tall grass
          <div className="mt-1 opacity-60">
            {backend === 'starting' && 'starting…'}
            {backend === 'webgpu' && `${v.grass.blades}k blades · WebGPU`}
            {backend === 'webgl' && `${v.grass.blades}k blades · WebGL 2 (no WebGPU)`}
            {backend === 'failed' && 'this browser cannot run WebGPU or WebGL 2'}
            {reduced && ' · calm wind (reduced motion)'}
          </div>
        </div>

        <div
          data-chrome
          className="pointer-events-none absolute bottom-4 left-1/2 flex w-max max-w-[96vw] -translate-x-1/2 flex-col items-center gap-2 sm:bottom-5"
        >
          <div className="flex items-center gap-1.5 sm:gap-2">
            <button type="button" className={pill} aria-label="rotate left" onClick={() => app.current?.turn(1)}>
              ⟲
            </button>
            <div className="pointer-events-auto flex rounded-full border border-white/20 bg-black/30 p-0.5 font-mono text-[11px] backdrop-blur">
              {(Object.keys(PRESETS) as (keyof typeof PRESETS)[]).map((key) => (
                <button
                  key={key}
                  type="button"
                  aria-pressed={preset === key}
                  onClick={() => applyPreset(key)}
                  className={`relative rounded-full px-2.5 py-1.5 transition-colors sm:py-1 ${preset === key ? 'text-black' : 'text-white/80 hover:text-white'}`}
                >
                  {preset === key && (
                    <motion.span
                      layoutId="preset"
                      className="absolute inset-0 rounded-full bg-white/85"
                      transition={{ type: 'spring', stiffness: 500, damping: 36 }}
                    />
                  )}
                  <span className="relative">{PRESETS[key].label}</span>
                </button>
              ))}
            </div>
            <button type="button" className={pill} aria-label="rotate right" onClick={() => app.current?.turn(-1)}>
              ⟳
            </button>
          </div>
          <p className="font-mono text-[10px] text-white/70 [text-shadow:0_1px_2px_rgba(0,0,0,0.5)]">
            {touch
              ? 'drag a finger through the grass · two fingers to turn and zoom'
              : 'move through the grass to part it · drag to turn · scroll to zoom'}
          </p>
        </div>
      </motion.main>
      <DialRoot
        position="top-right"
        theme="dark"
        defaultOpen={typeof window === 'undefined' || window.innerWidth >= 640}
        productionEnabled
      />
    </>
  )
}
