import { StrictMode } from 'react'
import { createRoot } from 'react-dom/client'
import 'dialkit/styles.css'
import '../../styles.css'
import { NBody } from './NBody.tsx'

/** WebGPU runs the force sum as GPU compute; without an adapter the CPU fallback takes over. */
async function hasWebGPU() {
  if (!('gpu' in navigator) || !navigator.gpu) return false
  try {
    return (await navigator.gpu.requestAdapter()) !== null
  } catch {
    return false
  }
}

void hasWebGPU().then((gpu) =>
  createRoot(document.getElementById('root')!).render(
    <StrictMode>
      <NBody gpu={gpu} />
    </StrictMode>,
  ),
)
