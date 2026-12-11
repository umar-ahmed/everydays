export type Day = {
  slug: string
  title: string
  concept: string
  date: string
}

// Add a day: append an entry here and create `/<slug>/index.html`.
export const days: Day[] = [
  {
    slug: '001',
    title: 'gooey cursor blobs',
    concept: 'A spring-chained trail of metaballs that stretches on fast moves and melts back into one blob.',
    date: '2026-11-21',
  },
  {
    slug: '002',
    title: 'bubble wrap',
    concept:
      'Physically based bubble wrap: an XPBD cloth with gas-filled domes on the GPU that pop, with synthesized sound, when you squeeze them.',
    date: '2026-11-22',
  },
  {
    slug: '003',
    title: 'terrain',
    concept:
      'A procedural mountain range eroded on the GPU: fractal noise terrain, rain carving valleys and river channels, sediment fans and cliffs, live.',
    date: '2026-11-23',
  },
  {
    slug: '004',
    title: 'spectral pathtracer',
    concept:
      'A 2D spectral pathtracer on the GPU: a flashlight, glass prisms that split white light into rainbows, and mirrors in triangle, circle and hexagon shapes you can drag and turn.',
    date: '2026-11-24',
  },
  {
    slug: '005',
    title: 'magnetic type',
    concept:
      'A magnifying glass made of type: letters in a variable font swell in weight and width as your cursor or finger nears, then spring back.',
    date: '2026-11-25',
  },
  {
    slug: '006',
    title: 'pluck lab',
    concept:
      'A row of strings you strum with your cursor or fingers, each one synthesized live by Karplus-Strong physical modelling in an AudioWorklet. No samples.',
    date: '2026-11-27',
  },
  {
    slug: '007',
    title: 'tall grass',
    concept:
      'A field of tall grass on the GPU under an isometric camera: wind with rolling gusts and curl-noise swirls bends tens of thousands of blades, and your cursor parts them.',
    date: '2026-12-10',
  },
  {
    slug: '008',
    title: 'n-body',
    concept:
      'Thousands of bodies pulling on each other on the GPU: colliding galaxies, the figure-eight three-body dance, a solar system and a collapsing cloud. Click to drop an attractor, drag to fling.',
    date: '2026-12-11',
  },
]

export const site = {
  name: 'everydays',
  description: 'Daily 30-minute interactive toys. One numbered day at a time.',
}
