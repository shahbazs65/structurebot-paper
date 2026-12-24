# StructureBot — Free Crypto Paper Trading Dashboard & Bot

## Quick Setup (100% Free)
1. Unzip this folder and upload **all files** (including `.github/workflows/`) to a new GitHub repository (`main` branch).
2. Go to **Settings → Pages → Source** and choose **GitHub Actions**.
3. Wait ~1 minute. Your live mobile app URL will appear (`https://<username>.github.io/<repo>/`).
4. Open that URL on your phone (Chrome/Safari) → **Add to Home Screen**. Every future code push to `main` automatically updates your mobile app!
5. *(Optional for Testnet orders)*: Go to **Settings → Secrets and variables → Actions** and add `BINANCE_API_KEY` and `BINANCE_API_SECRET` (Testnet keys only). GitHub Actions will run `binance_testnet_bot.py --once` every 15 minutes and update `paper_trades_log.csv`.

## Important Note
- Default `DRY_RUN = True` keeps everything safe with zero real money.
- Verify profitability across 100+ trades (after fees, funding & slippage) before ever turning this into a paid SaaS product or connecting live capital.
