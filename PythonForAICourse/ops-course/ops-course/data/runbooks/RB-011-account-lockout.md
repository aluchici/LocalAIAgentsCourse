# RB-011 Account lockout

**Owner:** IAM team

## Steps
1. Identify the source of failed attempts from directory logs (often a stale password on a mapped drive, phone or scheduled task).
2. Verify the user's identity through the service desk procedure before unlocking.
3. Unlock and ask the user to update stored credentials.
4. Service accounts: never reset a service account password without the application owner; coordinate the change with the jobs that use it.
