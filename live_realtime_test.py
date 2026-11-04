from app import score_single_transaction, threshold

print("=" * 75)
print("   LIVE REAL-TIME ZERO-DAY FRAUD DETECTION TESTER (INTERACTIVE MODE)")
print(f"   Loaded Model: zero_day_autoencoder.keras | Threshold: {threshold:.6f}")
print("=" * 75)

while True:
    print("\n--- Enter Live Transaction Parameters (or press Ctrl+C to exit) ---")
    try:
        amt = float(input("1. Transaction Amount (Rs.) [e.g., 1200 or 45000] : ") or 1200)
        geo_km = float(input("2. Distance from Last Txn (km) [e.g., 3 or 3500]  : ") or 3.0)
        ip_risk = float(input("3. Network IP Risk (0.0 to 1.0) [e.g., 0.1 or 0.95]: ") or 0.10)
        failed = int(input("4. Failed PIN Attempts (24h) [e.g., 0 or 6]       : ") or 0)
        tx_1h = int(input("5. Transactions in Last 1 Hour [e.g., 1 or 12]    : ") or 1)
        dev_amt = float(input("6. Deviation from User Mean (Rs.) [e.g., 100 or 42000]: ") or 100.0)
    except ValueError:
        print("Invalid number entered, using defaults...")
        continue

    live_payload = {
        "customer_id": 11453,
        "transaction_amount": amt,
        "geo_distance_from_last_txn": geo_km,
        "ip_risk_score": ip_risk,
        "failed_txn_count_24h": failed,
        "txn_count_1h": tx_1h,
        "amount_deviation_from_user_mean": dev_amt,
        "is_international": 1 if geo_km >= 1500 else 0,
        "post_auth_risk_score": max(ip_risk, min(1.0, failed * 0.15)),
        # Default normal baseline values for secondary attributes
        "kyc_level": 2,
        "credit_score_band": 3,
        "merchant_risk_score": 0.12 if ip_risk < 0.5 else 0.75,
        "avg_monthly_spend": 18000.0
    }

    res = score_single_transaction(live_payload)

    # Split XAI reasons separated by ' | ' into a clean sequential list
    xai_raw = res.get("xai_explanation", "")
    xai_list = [item.strip() for item in xai_raw.split("|") if item.strip()]

    # Extract short headline from forensic_summary
    summary_text = res.get("forensic_summary", "")
    headline = summary_text.split(":")[0] if ":" in summary_text else "TRANSACTION PROCESSED"

    print("\n" + "=" * 75)
    print(f"   REAL-TIME AUTOENCODER & XAI DECISION (Txn ID: #{res['transaction_id']})")
    print("=" * 75)

    print("\n[1] AUTOENCODER SCORING & DECISION")
    print(f"    1. Reconstruction MSE Error : {res['reconstruction_error']:.6f}")
    print(f"    2. Calibrated Threshold     : {res['threshold']:.6f}")
    print(f"    3. Assigned Security Tier   : {res['security_tier']}")
    print(f"    4. Final Transaction Status : {res['transaction_status']}")

    print("\n[2] FORENSIC TELEMETRY SUMMARY (POINT-BY-POINT)")
    print(f"    1. Security Verdict         : {headline}")
    print(f"    2. Attempted Amount         : ₹{res['transaction_amount']:,.2f}")
    print(f"    3. Origin Location          : {res['geo_location']}")
    print(f"    4. Endpoint Device Used     : {res['device_name']}")
    print(f"    5. Network / IP Address     : {res['ip_address']}")
    print(f"    6. Device Trust Status      : {res['device_trust_status']}")

    print("\n[3] EXPLAINABLE AI (XAI) — TOP ANOMALY REASONS (IN SEQUENCE)")
    for idx, reason in enumerate(xai_list, start=1):
        print(f"    Reason {idx} : {reason}")

    print("\n[4] SQLITE DATABASE AUDIT LOG")
    if "verification_id" in res:
        print(f"    • Verification Event ID     : #{res['verification_id']} (Saved in SQLite)")
    else:
        print("    • Verification Event        : Not Required (Instant Tier-1 Approval)")
    print("=" * 75)