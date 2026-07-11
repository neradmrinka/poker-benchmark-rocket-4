// PM2 process definitions for Poker44 miner rocket-4.
// - "poker-benchmark-rocket-4": the miner (env-driven launcher; loads .env, serves the trained model).
//   If the hotkey isn't yet registered on SN126 the neuron exits; pm2 keeps
//   retrying every 30s so the miner auto-starts the moment it is registered.
// - "poker-benchmark-rocket-4-retrain": daily auto-retrain on newly released benchmark data
//   (fires ~00:20 UTC, just after the 00:05 UTC benchmark auto-release).
const path = require('path');
const REPO = __dirname;
const PY = '/root/venv/bin/python';
const ENV = { PYTHONPATH: REPO + ':' + path.join(REPO, 'src'), PYTHONUNBUFFERED: '1' };

module.exports = {
  apps: [
    {
      name: 'poker-benchmark-rocket-4',
      script: 'neurons/run_miner.py',
      interpreter: PY,
      cwd: REPO,
      autorestart: true,
      max_restarts: 100000,       // keep retrying (e.g. until wallet registered)
      restart_delay: 30000,       // 30s between attempts
      min_uptime: 5000,
      env: ENV,
      out_file: path.join(REPO, 'logs', 'miner.out.log'),
      error_file: path.join(REPO, 'logs', 'miner.err.log'),
      merge_logs: true,
    },
    {
      name: 'poker-benchmark-rocket-4-retrain',
      script: 'scripts/retrain.py',
      interpreter: PY,
      cwd: REPO,
      autorestart: false,          // one-shot per cron trigger
      cron_restart: '20 0 * * *',  // daily 00:20 UTC (after 00:05 benchmark release)
      env: ENV,
      out_file: path.join(REPO, 'logs', 'retrain.out.log'),
      error_file: path.join(REPO, 'logs', 'retrain.err.log'),
      merge_logs: true,
    },
  ],
};
