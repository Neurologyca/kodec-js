# Security policy

## Reporting a vulnerability

Please report security issues privately by email to **support@neurologyca.com**, with
"Security" in the subject. Do not open a public issue for a vulnerability.

Include, if you can:

- the version of `@neurologyca/kodec` (`VERSION`, exported by `kodec.js`);
- the browser and operating system;
- the steps or a minimal page that reproduces the issue, and what an attacker gains.

We acknowledge every report within **5 business days** and keep you informed until it is resolved.

## Supported versions

Security fixes are released for the latest published major version. Versions distributed before
5.0.0 are not supported: upgrade to the latest 5.x.

## Scope

Kodec runs in the page that embeds it. It downloads its runtime components and models from the
URLs listed in `THIRD-PARTY-NOTICES.md`, or from the ones you configure. The default MediaPipe
`.task` files, and the speech weights when Kodec prefetches them, are verified against SHA-384 hashes
shipped in `kodec.js` (see `CHANGELOG.md`). Where the prefetch does not run (Safari and iOS, an
injected `transformers` module, a browser without the Cache API or without room for the weights)
transformers.js downloads them without that check; a file already in the browser cache is not
checked again, and the voice-activity model is never checked. If you self-host the models, you
verify them.
