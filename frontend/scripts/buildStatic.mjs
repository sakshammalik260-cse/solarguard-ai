import { spawnSync } from 'node:child_process'
import { fileURLToPath } from 'node:url'

const environment = { ...process.env, VITE_STATIC_DEMO: '1', VITE_PUBLIC_DEMO: '1' }
for (const [tool, args] of [
  ['typescript/bin/tsc', ['-b']],
  ['vite/bin/vite.js', ['build']],
]) {
  const executable = fileURLToPath(new URL(`../node_modules/${tool}`, import.meta.url))
  const result = spawnSync(process.execPath, [executable, ...args], {
    cwd: fileURLToPath(new URL('../', import.meta.url)),
    env: environment,
    stdio: 'inherit',
  })
  if (result.error) throw result.error
  if (result.status !== 0) process.exit(result.status || 1)
}
