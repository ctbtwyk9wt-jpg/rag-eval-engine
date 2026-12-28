# Single sign-on and user sessions

Growth and enterprise workspaces can require SAML single sign-on. Starter workspaces sign in with email and a one-time code.

## Sessions

A browser session lasts 12 hours. After 30 minutes without activity the user must confirm the second factor again.

## Provisioning

SCIM keeps users in sync with the identity provider. A user removed from the provider loses access within 10 minutes, and API keys created by that user are disabled at the same time.

## Lockout

Five failed codes in a row lock the account for 15 minutes.
