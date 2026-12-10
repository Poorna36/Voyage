# Deploying Voyage on Railway

The repository deploys as a single service: the root `Dockerfile` builds the
dashboard and the API into one image, and FastAPI serves the dashboard on
`/` and the API on `/api/*` (same origin, so no CORS setup is needed).

## Steps

1. Create a Railway project from the GitHub repository. Railway picks up
   `railway.json`, which builds with the `Dockerfile` and health-checks
   `/api/health`.
2. Set variables on the service:

   | Variable | Value |
   |---|---|
   | `VOYAGE_API_KEY` | A long random string. Needed to save matcher parameters from the Engine panel. Leave unset to keep config read-only. |
   | `VOYAGE_MAX_UPLOAD_MB` | Optional. Default 4096. |
   | `LOG_LEVEL` | Optional. Default `INFO`. |

   `PORT` is provided by Railway.
3. Attach a volume at `/app/data` so generated pairs, uploads and the
   pipeline run history survive redeploys.
4. Deploy. Check `https://<your-domain>/api/ready` returns `"status": "ready"`.

## Notes

- Run history is appended to `data/runs/history.jsonl` with a file lock,
  so several workers on one volume are fine.
- LightGlue runs on CPU (about 9 s per 600×600 pair). Use SIFT or LNIFT,
  or `matcher: "auto"`, for interactive use.
- To host the dashboard separately (Vercel, nginx), build
  `sih-dashboard/` with `VITE_API_BASE_URL=https://<api-domain>` and add
  that site's origin to the API's `CORS_ORIGINS`. `sih-dashboard/Dockerfile`
  is an nginx image for that case.
