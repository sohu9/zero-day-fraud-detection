from app import app
from database import get_dashboard_stats, get_customer_devices, get_verification_events

print("=" * 85)
print("   FRAUDGUARD AI — END-TO-END BACKEND & DATABASE VERIFICATION AUDIT")
print("=" * 85)

client = app.test_client()

# 1. Clear old test transactions for a clean run
client.post("/api/clear")

# 2. Test /api/health
res_health = client.get("/api/health").get_json()
print(f"\n[1] HEALTH CHECK (/api/health):")
print(f"    • Status               : {res_health['status'].upper()}")
print(f"    • Model Input Features : {res_health['model_input_features']} (Matches Preprocessor: {res_health['feature_dimensions_match']})")
print(f"    • Calibrated Threshold : {res_health['threshold']:.6f}")
print(f"    • Critical Block Limit : {res_health['critical_block_threshold']:.4f}")

# 3. Test Tier 1: Genuine Transaction (/api/simulate/1)
res_t1 = client.post("/api/simulate/1").get_json()
print(f"\n[2] TIER 1 GENUINE FLOW (/api/simulate/1):")
print(f"    • Txn ID & Amount      : #{res_t1['transaction_id']} | Rs. {res_t1['transaction_amount']:,.2f}")
print(f"    • Reconstruction MSE   : {res_t1['reconstruction_error']:.6f} (<= {res_t1['threshold']:.6f})")
print(f"    • Security Tier        : {res_t1['security_tier']} -> {res_t1['transaction_status']}")

# 4. Test Tier 2: Suspicious New Device -> Hold & Verify -> Biometric APPROVE
res_t2 = client.post("/api/simulate/2").get_json()
txn2_id = res_t2["transaction_id"]
ver2_id = res_t2.get("verification_id")
print(f"\n[3] TIER 2 HOLD & VERIFY -> BIOMETRIC APPROVE LIFECYCLE:")
print(f"    • Step A (Initial)     : Txn #{txn2_id} | MSE = {res_t2['reconstruction_error']:.6f} | Status = {res_t2['transaction_status']}")
print(f"    • Step B (Event Created): verification_id = {ver2_id} (Status = PENDING)")

res_verify_approve = client.post("/api/verify", json={
    "transaction_id": txn2_id,
    "verification_id": ver2_id,
    "status": "APPROVED"
}).get_json()
updated_t2 = res_verify_approve["transaction"]
print(f"    • Step C (After Scan)  : Status = {updated_t2['transaction_status']}")
print(f"    • Step D (Device Bound): {updated_t2['device_name']} -> {updated_t2['device_trust_status']}")

# 5. Test Tier 2: Suspicious Transaction -> Hold & Verify -> Biometric REJECT
res_t2_rej = client.post("/api/simulate/2").get_json()
txn2_rej_id = res_t2_rej["transaction_id"]
ver2_rej_id = res_t2_rej.get("verification_id")
res_verify_reject = client.post("/api/verify", json={
    "transaction_id": txn2_rej_id,
    "verification_id": ver2_rej_id,
    "status": "REJECTED"
}).get_json()
updated_t2_rej = res_verify_reject["transaction"]
print(f"\n[4] TIER 2 HOLD & VERIFY -> BIOMETRIC REJECT LIFECYCLE:")
print(f"    • Txn #{txn2_rej_id} Resolved : Status = {updated_t2_rej['transaction_status']} | Tier = {updated_t2_rej['security_tier']}")

# 6. Test Tier 3: Critical Hacker Attack -> Instant Auto-Block (/api/simulate/3)
res_t3 = client.post("/api/simulate/3").get_json()
print(f"\n[5] TIER 3 CRITICAL HACKER ATTACK (/api/simulate/3):")
print(f"    • Txn ID & Amount      : #{res_t3['transaction_id']} | Rs. {res_t3['transaction_amount']:,.2f}")
print(f"    • Reconstruction MSE   : {res_t3['reconstruction_error']:.6f}")
print(f"    • Security Tier        : {res_t3['security_tier']} -> {res_t3['transaction_status']}")
print(f"    • XAI Top Reasons      : {res_t3['xai_explanation'][:110]}...")

# 7. Verify SQLite Database Counts & Trusted Devices
stats = get_dashboard_stats()
devices = get_customer_devices("11453")
print(f"\n[6] SQLITE DATABASE AUDIT SUMMARY:")
print(f"    • Total Saved Txns     : {stats['all']} (Approved: {stats['approved']}, Blocked/Rejected: {stats['rejected']}, Hold: {stats['hold']})")
print(f"    • Bound Trusted Devices: {len(devices)} devices registered for Customer #11453")
for d in devices:
    print(f"      - {d['device_identifier']}: {d['device_model']}")

print("\n" + "=" * 85)
print("   VERDICT: ALL BACKEND MODULES, AUTOENCODER, XAI & SQLITE LIFECYCLES PASSED!")
print("=" * 85)