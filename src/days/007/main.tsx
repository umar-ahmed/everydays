import { StrictMode } from 'react'
import { createRoot } from 'react-dom/client'
import 'dialkit/styles.css'
import '../../styles.css'
import { Grass } from './Grass.tsx'

createRoot(document.getElementById('root')!).render(
  <StrictMode>
    <Grass />
  </StrictMode>,
)
