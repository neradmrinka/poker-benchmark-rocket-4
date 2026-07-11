// PM2 process definitions for Poker44 miner rocket-4.
// - "poker-benchmark-rocket-4": the miner (env-driven launcher; loads .env, serves the trained model)
// - "poker-benchmark-rocket-4-retrain": daily auto-retrain on newly released benchmark data
//   (fires ~00:20 UTC, just after the 00:05 UTC benchmark auto-release).
const path = require('path');
const REPO = __dirname;
const PY = '/root/venv/bin/python';

module.exports = {
  apps: [
    {
      name: 'poker-benchmark-rocket-4',
      script: 'neurons/run_miner.py',
      interpreter: PY,
      cwd: REPO,
      autorestart: true,
      max_restarts: 20,
      restart_delay: 5000,
      env: { PYTHONPATH: REPO + ':' + path.join(REPO, 'src'), PYTHONUNBUFFERED: '1' },
      out_file: path.join(REPO, 'logs', 'miner.out.log'),
      error_file: path.join(REPO, 'logs', 'miner.err.log'),
    },
    {
      name: 'poker-benchmark-rocket-4-retrain',
      script: 'scripts/retrain.py',
      interpreter: PY,
      cwd: REPO,
      autorestart: false,        // one-shot per cron trigger
      cron_restart: '20 0 * * *', // daily 00:20 UTC (after 00:05 benchmark release)
      env: { PYTHONPATH: REPO + ':' + path.join(REPO, 'src'), PYTHONUNBUFFERED: '1' },
      out_file: path.join(REPO, 'logs', 'retrain.out.log'),
      error_file: path.join(REPO, 'logs', 'retrain.err.log'),
    },
  ],
};
