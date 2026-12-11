#!/usr/bin/env bash
# Creates YOUR release key once. Keep the .jks file and passwords safe: losing them means you can never
# publish an update that installs over existing copies. Never commit the .jks.
set -euo pipefail
OUT="${1:-airswipe-release.jks}"
read -r -p "Key alias [airswipe]: " ALIAS; ALIAS="${ALIAS:-airswipe}"
read -r -s -p "Choose a keystore password: " PASS; echo
keytool -genkeypair -v -keystore "$OUT" -alias "$ALIAS" -keyalg RSA -keysize 4096 -validity 36500 \
        -storepass "$PASS" -keypass "$PASS" -dname "CN=AirSwipe, O=AirSwipe, C=US"
echo
echo "Add these four GitHub secrets (Settings > Secrets and variables > Actions):"
echo "  ANDROID_KEYSTORE_BASE64 = $(base64 < "$OUT" | tr -d '\n' | cut -c1-24)...   (full value: base64 < $OUT | tr -d '\\n')"
echo "  ANDROID_KEYSTORE_PASSWORD = (the password you typed)"
echo "  ANDROID_KEY_ALIAS = $ALIAS"
echo "  ANDROID_KEY_PASSWORD = (the same password)"
