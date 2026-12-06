import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'

// https://vite.dev/config/
export default defineConfig({
  plugins: [react()],
  build: {
    // three.js alone is ~530 kB minified; it is isolated in its own chunk.
    chunkSizeWarningLimit: 600,
    rolldownOptions: {
      output: {
        // Keep three.js and charting in their own long-cached chunks.
        advancedChunks: {
          groups: [
            { name: 'three', test: /node_modules[\\/]three/ },
            { name: 'charts', test: /node_modules[\\/](recharts|d3-|victory)/ },
            { name: 'react', test: /node_modules[\\/](react|react-dom|scheduler)[\\/]/ },
          ],
        },
      },
    },
  },
})
