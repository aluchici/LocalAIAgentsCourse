# RB-006 TLS certificate expiry

**Owner:** Platform team · **PKI:** internal bank CA

## Policy
- Certificates must be renewed at least 14 days before expiry.
- Only the internal CA may issue certificates for internal services. Self-signed certificates are not allowed in production.
- Private keys never leave the host or HSM; never send keys by e-mail or chat.

## Procedure
1. Generate a CSR on the host (2048-bit RSA minimum, or ECDSA P-256).
2. Submit the CSR through the PKI portal; approval by the service owner is required.
3. Install the certificate and the full chain; restart or reload the service in a change window.
4. Verify with `openssl s_client -connect host:443 -showcerts` and update the expiry in the inventory.
