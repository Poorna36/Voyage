# Voyage dashboard

React + TypeScript + Vite front end for the Voyage lunar co-registration API.

## Run

```bash
npm ci
npm run dev        # http://localhost:5173, talks to http://localhost:8000
```

Start the API from the repository root first (`python -m api.server`).
Point the dashboard at another backend with `VITE_API_BASE_URL` (see
`.env.example`). The backend must list the dashboard's origin in
`CORS_ORIGINS` unless it is one of the default dev ports (5173, 4173, 3000).

## Scripts

| command | what it does |
|---|---|
| `npm run dev` | dev server with HMR |
| `npm run lint` | oxlint |
| `npm run build` | type-check (`tsc -b`) and production build to `dist/` |
| `npm run preview` | serve the production build locally |

## Where things live

- `src/services/api.ts`: typed client for every backend endpoint.
- `src/hooks/useBackendData.ts`: health polling and shared backend state.
- `src/components/MoonWorkbenchOverlay.tsx`: workbench chrome (tabs, run button).
- `src/components/KeypointViewer.tsx`: 2D alignment views and deep zoom.
- `src/components/ResultsView.tsx`: Findings page and science exports.
- `src/components/EngineInspector.tsx`: matcher parameters and dataset manifest.

## Data honesty

Every number on the Findings page comes from the backend's registration
engine. Values the backend did not measure are shown as `—`. When the
backend is offline the workbench says so and runs are disabled; any
figures still visible are built-in sample data.

Saving matcher parameters needs the server's `VOYAGE_API_KEY`, entered in
the Engine panel (kept in session storage only).
