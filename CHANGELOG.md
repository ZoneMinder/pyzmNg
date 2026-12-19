# Changelog

All notable changes to this project will be documented in this file.


## [2.5.12] - 2026-12-19

### Bug Fixes

- warn when the config size does not match a fixed ONNX input ([858a2f4](https://github.com/ZoneMinder/pyzmNg/commit/858a2f4c5bac7074f3fc9578e787d3765a38aea0))
- read the Darknet input size from a .cfg that is not UTF-8 ([9a4fb4b](https://github.com/ZoneMinder/pyzmNg/commit/9a4fb4b7bbaa9472f09bb569a0a203eac21f554a))

### Documentation

- say that stock YOLOv3 and YOLOv4 run at 608x608 ([dd51090](https://github.com/ZoneMinder/pyzmNg/commit/dd51090d0908291fbf53fb41b695d2607f34f1a8))

### Miscellaneous

- bump version to v2.5.12 ([b57e16d](https://github.com/ZoneMinder/pyzmNg/commit/b57e16d9f8476bcfdfd0f688f7184c1eaa200dec))

## [2.5.11] - 2026-12-13

### Bug Fixes

- show the early-stop note only when Ultralytics stopped early ([bfb0f7e](https://github.com/ZoneMinder/pyzmNg/commit/bfb0f7eb08682ea8a52fd5dae3514f2224c3f917))
- on a fitness tie, report the later epoch as best ([b5b0af0](https://github.com/ZoneMinder/pyzmNg/commit/b5b0af0f119a2b758149c81cfdd255e8447488e9))
- report the epoch Ultralytics saved as best.pt ([5660ae6](https://github.com/ZoneMinder/pyzmNg/commit/5660ae6fda7c245bbabef552a49ba42d78af4996))
- read training losses when Ultralytics passes loss_items as a dict ([79b6305](https://github.com/ZoneMinder/pyzmNg/commit/79b6305c1c9dfb222f17fa12c1dbdf428a6b658c))

### Documentation

- update CHANGELOG for v2.5.11 ([f5d2d4c](https://github.com/ZoneMinder/pyzmNg/commit/f5d2d4c896de4b2047b9b1e749e9db2952cd1452))
- name the exact Ultralytics release that switched loss_items ([43d182a](https://github.com/ZoneMinder/pyzmNg/commit/43d182aeb0c0bad83ec76bd446c947453bf54545))

### Features

- treat ZoneMinder Inactive and Privacy zones as holes ([edf6a77](https://github.com/ZoneMinder/pyzmNg/commit/edf6a7771c7b575a3796d6e2fe14cff4c77935e6))

### Miscellaneous

- bump version to v2.5.11 ([57f198e](https://github.com/ZoneMinder/pyzmNg/commit/57f198e8a67451a52a892915abe19bb0856a81d1))

### Refactoring

- move zone filtering into pyzm/ml/zone_filter.py ([766d275](https://github.com/ZoneMinder/pyzmNg/commit/766d2754765faa39d90c711a05f9604a5332a1f5))

## [2.5.10] - 2026-12-07

### Bug Fixes

- keep only fetch errors for URL-mode retry, name them in the warning ([a3a2fa4](https://github.com/ZoneMinder/pyzmNg/commit/a3a2fa4fc206e832734db3793a7e9a2377470095))
- retry frames the gateway cannot fetch in URL mode ([8d1f9a5](https://github.com/ZoneMinder/pyzmNg/commit/8d1f9a58097a234e3cb14fe361670f715890007b))

### Documentation

- update CHANGELOG for v2.5.10 ([9560761](https://github.com/ZoneMinder/pyzmNg/commit/95607617559a6c0ea0c537f822de604908e5aff4))
- explain the URL-mode fetch-failure log lines ([c1c4440](https://github.com/ZoneMinder/pyzmNg/commit/c1c44406591a6ac27a3a8a70b72eb1a5ab738ca3))

### Miscellaneous

- bump version to v2.5.10 ([4fb61ef](https://github.com/ZoneMinder/pyzmNg/commit/4fb61efc55d307ceffb273c6fbce8f2b8cad37f5))

## [2.5.9] - 2026-11-19

### Bug Fixes

- move a YOLO model's lock with its CPU fallback and GPU restore ([7fd7a70](https://github.com/ZoneMinder/pyzmNg/commit/7fd7a70bc30c0903c08611cab85d3700d992e11a))
- keep v1 lock keys working on multi-worker gateways ([1bfb33c](https://github.com/ZoneMinder/pyzmNg/commit/1bfb33c24a4789f164a463dc34f13a5a66c4d678))
- name and size locks by the processor a backend really uses ([c4a5440](https://github.com/ZoneMinder/pyzmNg/commit/c4a5440b3f2fc543b29d4a5751b1eb1b927a66fc))
- accept max_size: "800px" and ignore a bad max_size with a warning ([f98ee49](https://github.com/ZoneMinder/pyzmNg/commit/f98ee49a46f7195ef01092e1bb2041eb315aff46))
- don't apply max_size client-side to gateway models ([f9176da](https://github.com/ZoneMinder/pyzmNg/commit/f9176daeff0663450aa871d4049cde9383db70c1))
- treat max_size as a pre-inference downscale, not an area cap ([470a799](https://github.com/ZoneMinder/pyzmNg/commit/470a7993351f88294e2bf4175e04367d03b4cfa7))

### Documentation

- update CHANGELOG for v2.5.9 ([8c4b174](https://github.com/ZoneMinder/pyzmNg/commit/8c4b1741a9f624cf6bed9301c769f95ab8262e8c))
- document max_size as a per-model downscale ([c72c804](https://github.com/ZoneMinder/pyzmNg/commit/c72c80491eedd8b8cdccdfea5c08e4398afc8b57))

### Miscellaneous

- bump version to v2.5.9 ([5af9341](https://github.com/ZoneMinder/pyzmNg/commit/5af934161f3077235db0d863cfb0bb996e4b22e2))

### Testing

- keep the ALPR resize test with the other ALPR tests ([f4b9e65](https://github.com/ZoneMinder/pyzmNg/commit/f4b9e65bbd4b25cdd010f72569ae49595cf5d0aa))
- give the serve test mocks a real ModelConfig ([b89b7a3](https://github.com/ZoneMinder/pyzmNg/commit/b89b7a3b4a36448d3a8d69ea7290ee0dc03893a4))

## [2.5.8] - 2026-11-17

### Bug Fixes

- load models lazily in detect_event so Coral loads under the lock ([fe0dff1](https://github.com/ZoneMinder/pyzmNg/commit/fe0dff101842a78252cc91e6ee254c324a59b979))
- put PortalockerMixin first so backend locks aren't no-ops ([a93ccaf](https://github.com/ZoneMinder/pyzmNg/commit/a93ccaff0fe4b376420672b3472a835037722d15))

### Documentation

- update CHANGELOG for v2.5.8 ([5d1b614](https://github.com/ZoneMinder/pyzmNg/commit/5d1b6142022f9b001ed3db2bf8dc5daaac924218))

### Miscellaneous

- bump version to v2.5.8 ([df839a7](https://github.com/ZoneMinder/pyzmNg/commit/df839a7c76346dba393ebc7e9259635de00b796a))

## [2.5.7] - 2026-11-07

### Bug Fixes

- read the pre-NMS layer for yolo26 on OpenCV 4.x ([bc2023e](https://github.com/ZoneMinder/pyzmNg/commit/bc2023ef5e7bcb1d77a6a32e26acea3b0c766a4b))
- read the version with open(), not codecs.open() ([8dac7bf](https://github.com/ZoneMinder/pyzmNg/commit/8dac7bf713aed3f1a1e2c118b938a834c85dea26))

### Documentation

- update CHANGELOG for v2.5.7 ([1dd1249](https://github.com/ZoneMinder/pyzmNg/commit/1dd12497b62b72e368b95b875068d028a48f65ac))
- point arm() docstring at the guide for cause filtering ([401b999](https://github.com/ZoneMinder/pyzmNg/commit/401b9998fa9247929afc809a3540c1b13477986d))

### Features

- optional event cause for Monitor.arm() ([ced8657](https://github.com/ZoneMinder/pyzmNg/commit/ced8657400939689590a5dcc01b5212f102dbe45))

### Miscellaneous

- bump version to v2.5.7 ([8a0e67b](https://github.com/ZoneMinder/pyzmNg/commit/8a0e67be5f7efc8da6645b7b49008a1bbbc929ea))

## [2.5.6] - 2026-10-25

### Bug Fixes

- ALPR request timeouts, masked errors keep their frames, ZMS path fallback ([9248983](https://github.com/ZoneMinder/pyzmNg/commit/9248983313705d31c35c2d841acb7a6ce5e7e1bf))
- run mutation tests without writing bytecode ([c9c0b1f](https://github.com/ZoneMinder/pyzmNg/commit/c9c0b1fa7525be2a5259898d759a502dea6aec78))
- keep fallback time formats with dateparser, retry transient server reads ([ab54ac8](https://github.com/ZoneMinder/pyzmNg/commit/ab54ac8d3398203d2889d1a6f0d35ba29268886c))
- address review of the thin-client change ([db654c6](https://github.com/ZoneMinder/pyzmNg/commit/db654c6775e7fd458aa3659dbec2d950471b6de5))
- bound login requests, mask tokens in errors, add ZMLoginError ([16796d9](https://github.com/ZoneMinder/pyzmNg/commit/16796d98763a56561f4eed24c3b6f793c0cbe877))

### Documentation

- update CHANGELOG for v2.5.6 ([f84ee5f](https://github.com/ZoneMinder/pyzmNg/commit/f84ee5f43b972796e168a4f69b0de0bc564c7dc8))
- record ZM API quirks found while adding the client features ([f7b3d58](https://github.com/ZoneMinder/pyzmNg/commit/f7b3d580cc64437270eaa6fb7efbed5d11dde92e))
- list every package per extra and document the new client features ([9a7d657](https://github.com/ZoneMinder/pyzmNg/commit/9a7d657dfe5875dbe9805b6c6dfde80c4036496e))

### Features

- slimmer base install, ZM 1.37+ monitor state, event counts, stream URL fixes ([8d6c6f8](https://github.com/ZoneMinder/pyzmNg/commit/8d6c6f8a52093432206bc4d8dea6bca2bdbc81cb))

### Miscellaneous

- bump version to v2.5.6 ([b216ad7](https://github.com/ZoneMinder/pyzmNg/commit/b216ad7bc2509255a3a672c409e75846c455e42c))

### Testing

- assert the timeout itself, not the new constant ([ba64626](https://github.com/ZoneMinder/pyzmNg/commit/ba646263ad42547909c3f7bf815944d2589b7968))

## [2.5.5] - 2026-10-25

### Bug Fixes

- address review of the optional driver change ([1d5e320](https://github.com/ZoneMinder/pyzmNg/commit/1d5e320237bbae844e5a798af13ffdf39b06daac))
- keep ML e2e tests out of Tier-1 ([2c4558b](https://github.com/ZoneMinder/pyzmNg/commit/2c4558b959b383e3176bbee0590176112649673d))
- fix(ml): prevent object labels from clipping at top and right image b… in [#73](https://github.com/ZoneMinder/pyzmNg/pull/73) ([52e4c0a](https://github.com/ZoneMinder/pyzmNg/commit/52e4c0ac44de2f5fae39e1775a0ec443ab415b18))
- option 1 for an existing tag is a new version ([75a68dd](https://github.com/ZoneMinder/pyzmNg/commit/75a68ddf71c9d306d80c84567dfde10475aacb71))

### CI/CD

- run the gate, proven red, mutation smoke, PR check, and ES contract ([7e3b0d7](https://github.com/ZoneMinder/pyzmNg/commit/7e3b0d7d124e26b6d5e5ae29e094ce0a7bf406a7))

### Documentation

- update CHANGELOG for v2.5.5 ([d259e7f](https://github.com/ZoneMinder/pyzmNg/commit/d259e7f9954d08725a7b16545299f3e1e75d16a2))
- zm.conf is auto-discovered, not only read from /etc/zm ([4991297](https://github.com/ZoneMinder/pyzmNg/commit/4991297b66dd4fa93c1927d5e72a32d8d24dd76d))
- tighten the DB driver docs and add pyzm.zm.db to the API reference ([42d99a4](https://github.com/ZoneMinder/pyzmNg/commit/42d99a4d9e2b759cc3cca87aae3c367bd57ca4c3))
- list the db extra in setup_venv.sh's usage ([4ed01aa](https://github.com/ZoneMinder/pyzmNg/commit/4ed01aae0a0bef339325b5db77fa54ff5028ac6e))
- separate install.sh's driver removal from the manual steps ([8a8ee5a](https://github.com/ZoneMinder/pyzmNg/commit/8a8ee5ac7d84798956683ed9c861aaaaedd8592d))
- record PyMySQL differences in the domain playbook ([db7e164](https://github.com/ZoneMinder/pyzmNg/commit/db7e164dcbee5a3255271b29d957828c13c68f49))
- describe the db extra, driver choice and logging without a DB ([f59d6e3](https://github.com/ZoneMinder/pyzmNg/commit/f59d6e3a85fe49053e92712f6690d493f208aadb))
- say up front when zmesNg users need the pyzm install page ([f4a1ff1](https://github.com/ZoneMinder/pyzmNg/commit/f4a1ff1955180e3f00575b56c697b19048ddfcd3))
- make gate takes about 10 seconds ([d4af967](https://github.com/ZoneMinder/pyzmNg/commit/d4af9677e968a550774d3875ebfd4ae805c6c1ca))

### Features

- make the MySQL driver optional and add PyMySQL ([881dd5c](https://github.com/ZoneMinder/pyzmNg/commit/881dd5c17827bd53f368c0fb65c012d768426920))

### Miscellaneous

- bump version to v2.5.5 ([4434fdd](https://github.com/ZoneMinder/pyzmNg/commit/4434fdde9625601c93a7417370e4ff0c85a50595))
- print skip reasons in make gate ([1b8d58d](https://github.com/ZoneMinder/pyzmNg/commit/1b8d58dbf9eb972d888aa4a763d26d234fe0804a))
- run the ratchet in make gate and add a pre-commit hook ([5526637](https://github.com/ZoneMinder/pyzmNg/commit/55266376060e592fa9ebee9693fc40fb63ce965b))
- add the PR body check and a PR template ([c7c24e3](https://github.com/ZoneMinder/pyzmNg/commit/c7c24e3afc893c4297f7a10c9db6fe8b34b244bc))
- add a mutation smoke for redaction, the wire dict, and throttling ([c229ed2](https://github.com/ZoneMinder/pyzmNg/commit/c229ed271b7d7fa3c34889867589700ccfbe3fff))
- add proven red, running a branch's tests against the old code ([950df17](https://github.com/ZoneMinder/pyzmNg/commit/950df173d7c93cc19db05864455d20ee925cddb5))
- add the count ratchet, seeded with today's violations ([7485c7a](https://github.com/ZoneMinder/pyzmNg/commit/7485c7a1669177af78480d82940dd6085923117a))
- move agent rules to gap-trap instruction files with a gate ([f496b7b](https://github.com/ZoneMinder/pyzmNg/commit/f496b7ba4f0888c5364257ecb9c12544cd92ba54))

### Testing

- assert the full connect call in the host:port variant ([64ebaf5](https://github.com/ZoneMinder/pyzmNg/commit/64ebaf59ea521c0c92594b578d70fceb627be765))

## [2.5.4] - 2026-10-03

### Bug Fixes

- declare imutils in the ml extra ([707d40a](https://github.com/ZoneMinder/pyzmNg/commit/707d40ae29d7d1b1dabd5db2994687dd31382af0))
- warn on short token_secret; test secrets work with PyJWT 2.11+ ([3c83bf5](https://github.com/ZoneMinder/pyzmNg/commit/3c83bf57818558397a703cc2f39aabdeadb43c93))
- parse events whose Frames/AlarmFrames/MaxScore are NULL ([aa7896f](https://github.com/ZoneMinder/pyzmNg/commit/aa7896f2401af4611a2dd6f04b945c82019d3d12))
- mask the OpenALPR secret_key in log lines ([afcb373](https://github.com/ZoneMinder/pyzmNg/commit/afcb3736be617f380ac4ae0c7c306510d453e5c5))
- mask ZM credentials in log lines that print URLs ([ab1464b](https://github.com/ZoneMinder/pyzmNg/commit/ab1464b9b74026c1bc59e7e9c78a4291ef806e9d))
- put the reason on the model load ERROR line ([c391eb1](https://github.com/ZoneMinder/pyzmNg/commit/c391eb1d2e51c66f8c804175bd2e4058b9aa323a))
- is_throttled handles timezone-aware LastNotifiedAt ([657321d](https://github.com/ZoneMinder/pyzmNg/commit/657321d6c01b5a256d3ae7e79df98d098230562a))
- write past-detection file atomically ([46dd7e0](https://github.com/ZoneMinder/pyzmNg/commit/46dd7e08d097abe07b1e075b2909f0e669a0a735))
- let GatewayUnreachable escape multi-frame detection ([69ea978](https://github.com/ZoneMinder/pyzmNg/commit/69ea978cb0c7a92cd5083920ed2e7f721195c2ba))

### Documentation

- update CHANGELOG for v2.5.4 ([9348874](https://github.com/ZoneMinder/pyzmNg/commit/93488742b66c74ed8f2920e057a3dc1fedce1c64))

### Miscellaneous

- bump version to v2.5.4 ([d504b80](https://github.com/ZoneMinder/pyzmNg/commit/d504b8020daac937ea1207d88333c3ebf063489c))

### Testing

- pass with current dependency releases (starlette 1.x, OpenCV 5) ([bea5ccd](https://github.com/ZoneMinder/pyzmNg/commit/bea5ccd4864cc45f0e6bf74937d57004189d0bd5))
- keep any_event out of test_delete_event ([a033683](https://github.com/ZoneMinder/pyzmNg/commit/a033683a85cde1d7a4b979c26c2dd90a2c96cd9d))
- pin what the OpenALPR backend logs about its request URL ([1068245](https://github.com/ZoneMinder/pyzmNg/commit/106824558202a45a8ba2dc3c611ed9cac3249cf2))
- pin log lines that carry ZM and frame URLs ([ba21581](https://github.com/ZoneMinder/pyzmNg/commit/ba2158160d70e95628968e3e4fbccedb2e84ee33))
- pin model load failure handling in the pipeline ([3eac5a2](https://github.com/ZoneMinder/pyzmNg/commit/3eac5a283e433a32c160297e78cfcdba1c51c569))
- pin Notification LastNotifiedAt parsing and naive throttle ([b50dbcc](https://github.com/ZoneMinder/pyzmNg/commit/b50dbcc4f524a4ac5bd31b49e28aba55543437b6))
- pin past-detection file format, modes and error handling ([491367c](https://github.com/ZoneMinder/pyzmNg/commit/491367c967779c91cc4eade6b7222e08ab6182c3))
- pin per-frame error handling in multi-frame detection ([54e6837](https://github.com/ZoneMinder/pyzmNg/commit/54e68373e2e967d5cbc4d17bab8c63716fcb3c7b))

## [2.5.3] - 2026-09-18

### Bug Fixes

- point the Darknet error at a 4.x OpenCV install ([f510a15](https://github.com/ZoneMinder/pyzmNg/commit/f510a15d1ab0d3f4af415856e7e484c920688f4b))
- fail readably when OpenCV 5 drops Darknet support ([66e603f](https://github.com/ZoneMinder/pyzmNg/commit/66e603f398e52020dba85f006038723fe0bbb425))

### Documentation

- update CHANGELOG for v2.5.3 ([cb3c95f](https://github.com/ZoneMinder/pyzmNg/commit/cb3c95f811256708e2384c529f74d6fe7b099169))
- recommend ONNX models over Darknet for OpenCV headroom ([38d4463](https://github.com/ZoneMinder/pyzmNg/commit/38d4463e75d9c7f0219e13a72d4acf30aeb0b7e4))

### Miscellaneous

- bump version to v2.5.3 ([8d03c90](https://github.com/ZoneMinder/pyzmNg/commit/8d03c90c313dec58104495eb4f8c4fb43b24a879))

## [2.5.2] - 2026-08-29

### Bug Fixes

- retry the GPU after a CUDA failure instead of pinning to CPU ([65f83a7](https://github.com/ZoneMinder/pyzmNg/commit/65f83a79d6a4e629d0573e01253214e6036fb7d8))

### Documentation

- update CHANGELOG for v2.5.2 ([f6db4a4](https://github.com/ZoneMinder/pyzmNg/commit/f6db4a4193b81d6a3cb469427a86ee18fb3f9c7e))
- correct zone_match_strategy placement, export the enum ([8bb979b](https://github.com/ZoneMinder/pyzmNg/commit/8bb979b1afeee46dc0a7ba310d5f3d4e554723d2))

### Features

- report the processor each model is running on ([37e4ad3](https://github.com/ZoneMinder/pyzmNg/commit/37e4ad392df07a7c621a4523dea84e9611bade9b))
- make zone resolution selectable with zone_match_strategy ([270eaf6](https://github.com/ZoneMinder/pyzmNg/commit/270eaf637c77c910c9b6497454eff8d22d45109b))

### Miscellaneous

- bump version to v2.5.2 ([ad84827](https://github.com/ZoneMinder/pyzmNg/commit/ad84827d970cdfcdb9d495947e7c9f59a25d3750))

### Refactoring

- drop the unreachable retry flag on the CPU fallback ([9a687d3](https://github.com/ZoneMinder/pyzmNg/commit/9a687d33cc9e93c563148604f43330825406722a))

## [2.5.1] - 2026-07-30

### Bug Fixes

- report a missing onnx package instead of swallowing it ([ad0ddd5](https://github.com/ZoneMinder/pyzmNg/commit/ad0ddd5d783b0ab9e599f3646503ff379b3f3be1))
- match RequestException before ValueError on frame fetch ([47186aa](https://github.com/ZoneMinder/pyzmNg/commit/47186aae4f252bbe0afe51652235ea68c37e3110))
- don't let a frame-fetch timeout abort the event ([5d5e63e](https://github.com/ZoneMinder/pyzmNg/commit/5d5e63e8c0b091ec21da1ea8474dbbef98a9bb95))
- reject a model that resolved to a framework with no weights ([3f1c5f0](https://github.com/ZoneMinder/pyzmNg/commit/3f1c5f047c9dd30c0e84559a599383f7fff24c45))

### Documentation

- update CHANGELOG for v2.5.1 ([42886bb](https://github.com/ZoneMinder/pyzmNg/commit/42886bba145774f9be76a4c5d65412aa67fd487e))
- point at pyzmng.readthedocs.io and connect the remote sections ([b9dd2e9](https://github.com/ZoneMinder/pyzmNg/commit/b9dd2e97aae52c0837f2d23e1d811513ad4beeec))
- say why the models shorthand serves YOLO but not faces ([33eec7d](https://github.com/ZoneMinder/pyzmNg/commit/33eec7dd3cae6d7a26c2c1af766c79c58625d756))

### Miscellaneous

- bump version to v2.5.1 ([de15e08](https://github.com/ZoneMinder/pyzmNg/commit/de15e083a59db0cf3d1aa806c9f009e27dfadbcb))

## [2.5.0] - 2026-07-26

### Bug Fixes

- give the client back the settings it owns in remote mode ([4ec4197](https://github.com/ZoneMinder/pyzmNg/commit/4ec4197a9d46e0aa8df8d7dbc917ccb8b229ccca))
- keep tracebacks when logging exceptions to ZM ([1081771](https://github.com/ZoneMinder/pyzmNg/commit/1081771678d15d9dae8aea7dfa8dcec01ccef84b))
- clear warning when the gateway lacks a requested model ([1bc1cf0](https://github.com/ZoneMinder/pyzmNg/commit/1bc1cf0f084737a7dbd7b360fc24cd1177bde0b5))

### Documentation

- update CHANGELOG for v2.5.0 ([8eb4bdf](https://github.com/ZoneMinder/pyzmNg/commit/8eb4bdf7e601d09e6b628698271c078ddda036f9))
- install from release packages, and point at [full] for training ([8ff8efb](https://github.com/ZoneMinder/pyzmNg/commit/8ff8efbdcbef618b7c8482c544f3f4095b34fedc))
- correct the serve guide after the dumb-gateway rework ([0d448a8](https://github.com/ZoneMinder/pyzmNg/commit/0d448a8f4df2d07a285916c32f2817e382630f73))

### Features

- serve a model under the name clients ask for ([397e02c](https://github.com/ZoneMinder/pyzmNg/commit/397e02c08673df08773222929b4f16ba0508b1d3))
- URL mode — gateway fetches frames from ZM (default) ([ed15814](https://github.com/ZoneMinder/pyzmNg/commit/ed15814b26b5123f63dfe6841b19dc24aeb8c30b))
- dumb remote inference gateway with local↔remote parity ([08358bc](https://github.com/ZoneMinder/pyzmNg/commit/08358bc5273183539a0f4583d7a27aadb029706f))

### Miscellaneous

- run e2e verbosely (-v) so test names show ([4096c97](https://github.com/ZoneMinder/pyzmNg/commit/4096c973dd145e8facf764b17120e162057a7b77))
- run real-model remote parity e2e before release ([19f8799](https://github.com/ZoneMinder/pyzmNg/commit/19f87999b01d3e86536987f616611077d9d30b25))
- validate once, --no-verify internal pushes ([8c53fca](https://github.com/ZoneMinder/pyzmNg/commit/8c53fca87df011f65f6db6851a0732f994c25aff))

### Testing

- real-ZM URL-mode local↔remote parity ([8328b61](https://github.com/ZoneMinder/pyzmNg/commit/8328b61741ae55b15cef79f330db6f5308d38907))
- multi-type + multi-frame local↔remote parity ([48199f7](https://github.com/ZoneMinder/pyzmNg/commit/48199f792c2b995b245f205487e998c156ec82aa))

## [2.4.0] - 2026-07-23

### Bug Fixes

- return None on 404 for JSON endpoints instead of BAD_IMAGE ([fb48632](https://github.com/ZoneMinder/pyzmNg/commit/fb48632bb713fab8f2728743f3f47e6e8a145eec))
- correct multi-worker auth, guard stop_on_match, docs ([2699097](https://github.com/ZoneMinder/pyzmNg/commit/2699097639d09654b87905c3e520178714838400))
- address review feedback before merge ([6b23851](https://github.com/ZoneMinder/pyzmNg/commit/6b23851256957826acad77824c91cbc12cce85b1))
- retry transient connection drops instead of crashing ([563584f](https://github.com/ZoneMinder/pyzmNg/commit/563584fdbaf1d45ea13685f8a30af9ee6d38cfb5))

### Documentation

- update CHANGELOG for v2.4.0 ([1088cb9](https://github.com/ZoneMinder/pyzmNg/commit/1088cb9a02a00be03c30aa70b014be7bcc6affc8))

### Features

- remote gateway URL mode improvements ([0b0c3ea](https://github.com/ZoneMinder/pyzmNg/commit/0b0c3eaa6b80eb878e6735f6f4bde51318ee1db6))

### Miscellaneous

- auto-run cross-repo ES+pyzm e2e, abort on failure ([66e3e16](https://github.com/ZoneMinder/pyzmNg/commit/66e3e161042d26e0b03606bd2f8e886f67f81867))
- show ~ instead of $HOME in the validation prompt ([8180377](https://github.com/ZoneMinder/pyzmNg/commit/8180377e206f8993195a0fd54bb5073ccff2274e))
- prompt for cross-repo ES+pyzm e2e before releasing ([e9309f5](https://github.com/ZoneMinder/pyzmNg/commit/e9309f572c3f8e753fef03ff1466ec890643a077))
- bump version to v2.4.0 ([323c45f](https://github.com/ZoneMinder/pyzmNg/commit/323c45f2495bf028dcbbccdf869a39ae03ef5c31))
- add local pre-push test gate, strict pytest, e2e-require ([eb91009](https://github.com/ZoneMinder/pyzmNg/commit/eb91009cada5858add9c2124278eef6b8bdb65cf))

### Testing

- assert a positive detection instead of isinstance(list) ([3508680](https://github.com/ZoneMinder/pyzmNg/commit/350868033bf373ad07eb97ee729d66ef9959bce3))
- return a fresh DetectionResult per detect() call ([3538bcf](https://github.com/ZoneMinder/pyzmNg/commit/3538bcf2febb435221cfa7420627e3097d2f5ccc))
- cover best-frame selection across gateway frames ([edf1226](https://github.com/ZoneMinder/pyzmNg/commit/edf122662b68a62105a91ed16973b104e17abfc0))
- cover pattern filter and 404-retry branch ([71a5972](https://github.com/ZoneMinder/pyzmNg/commit/71a59720b522a89d00416c15065faae3bfeabcb6))
- cover notification getters + [#56](https://github.com/ZoneMinder/pyzmNg/issues/56) None-path for getters ([3a6bba3](https://github.com/ZoneMinder/pyzmNg/commit/3a6bba30398d7a18dcbc1ba0604bfd5c3e2572ff))
- cover Notification should_notify/is_throttled/monitors ([fc5f664](https://github.com/ZoneMinder/pyzmNg/commit/fc5f664513c14f731f2dba941c1121451363883b))
- lock DetectionResult wire contract (ES boundary) ([1a8cb14](https://github.com/ZoneMinder/pyzmNg/commit/1a8cb14df03ca58369e1b9005c9c5cf97c2a60bd))
- remove hardcoded /home path from serve subprocess launch ([0e8e275](https://github.com/ZoneMinder/pyzmNg/commit/0e8e2756d276773d9daf747efba76c5276ab0a59))
- lock idempotent-only retry contract; fix PUT comment ([#51](https://github.com/ZoneMinder/pyzmNg/issues/51)) ([6b21aa6](https://github.com/ZoneMinder/pyzmNg/commit/6b21aa6e8c5630398709400151e6d85f36c1453c))

## [2.3.8] - 2026-07-19

### Documentation

- update CHANGELOG for v2.3.8 ([1b67233](https://github.com/ZoneMinder/pyzmNg/commit/1b67233c21abb0e19bb4521566c8473527d1d839))

### Features

- auto-discover zm.conf across common locations ([4c472d3](https://github.com/ZoneMinder/pyzmNg/commit/4c472d39b45ab87058c023adc2a8a329a40bd58b))

### Miscellaneous

- bump version to v2.3.8 ([9358162](https://github.com/ZoneMinder/pyzmNg/commit/9358162ae144e0c6a47595d469fb1cac3592655f))

## [2.3.7] - 2026-06-03

### Bug Fixes

- use absolute logo URL so it renders on PyPI ([fa36e4f](https://github.com/ZoneMinder/pyzmNg/commit/fa36e4fa41e26a760a797927cf0232605eb96464))

### Documentation

- update CHANGELOG for v2.3.7 ([4294a7e](https://github.com/ZoneMinder/pyzmNg/commit/4294a7e383b9e541c99b25fdad00b55615ef85f2))
- point repo references to ZoneMinder/pyzmNg ([bd8ebbb](https://github.com/ZoneMinder/pyzmNg/commit/bd8ebbbbb583d20d5e9eeeb8029602e793ddbae8))

### Miscellaneous

- bump version to v2.3.7 ([7f219c2](https://github.com/ZoneMinder/pyzmNg/commit/7f219c2cbd0b50a0f2a2bd9eb96b9efc08ba9d8b))
- finish ZoneMinder/pyzmNg rename sweep ([6c8b9d1](https://github.com/ZoneMinder/pyzmNg/commit/6c8b9d1058746efa29bb4e92189533cc7e4487ea))

## [2.3.6] - 2026-05-16

### Bug Fixes

- default convert_snapshot_to_fid to False ([1b5ba74](https://github.com/ZoneMinder/pyzmNg/commit/1b5ba74c44c979a239498f9ee08f1a57c2c213c4))

### Documentation

- update CHANGELOG for v2.3.6 ([8193f53](https://github.com/ZoneMinder/pyzmNg/commit/8193f53851855d6c65e385e56a16eab066910c20))
- explain log path resolution and add testing recipes ([2312b0a](https://github.com/ZoneMinder/pyzmNg/commit/2312b0a13bea7b2e3ead4a6762663ab8e98d92e3))

### Miscellaneous

- bump version to v2.3.6 ([1a9ccd8](https://github.com/ZoneMinder/pyzmNg/commit/1a9ccd842a31e8e46691ebe25e6ff414e4775d97))

## [2.3.5] - 2026-05-12

### Bug Fixes

- honor ZM_PATH_LOGS from zm.conf in setup_zm_logging ([ad174b7](https://github.com/ZoneMinder/pyzmNg/commit/ad174b7cdb93dbf000e790ea9b717dadb89f2c29))

### Documentation

- update CHANGELOG for v2.3.5 ([24a16a6](https://github.com/ZoneMinder/pyzmNg/commit/24a16a67c3909e5a699d4390671cd356ad291dac))
- rename zmNinjaNG to zmNinjaNg for consistent casing ([832db72](https://github.com/ZoneMinder/pyzmNg/commit/832db7248d002c4cd7772159a9fc8fad2f03e8ac))

### Features

- add get_logpath() and get_log_file() public helpers ([29adfcf](https://github.com/ZoneMinder/pyzmNg/commit/29adfcf2d9f9a8d81a42e86e9a0c92977f44982d))

### Testing

- scope sys.modules mocks to avoid polluting later tests ([d0d6a24](https://github.com/ZoneMinder/pyzmNg/commit/d0d6a248cbbac8fd4c8ef949e391bf7258da2e4b))

## [2.3.4] - 2026-04-08

### Bug Fixes

- rescale zone polygons in remote gateway image-upload path ([6b15af1](https://github.com/ZoneMinder/pyzmNg/commit/6b15af17a569f470e02ed5c39711323b5220663e))

### Documentation

- update CHANGELOG for v2.3.4 ([63e7bfb](https://github.com/ZoneMinder/pyzmNg/commit/63e7bfbd5f5cd024f98ec1a86013df1c76d02294))
- rename Event Server v7+ to EventServerNg and zmes to zmesNg ([8c0910a](https://github.com/ZoneMinder/pyzmNg/commit/8c0910a11ced92876084da8d1235c757e8560945))
- removed the tips - not useful ([4674c31](https://github.com/ZoneMinder/pyzmNg/commit/4674c316d3b2a58cbd6bdbeae42a2c9315596c4a))

### Miscellaneous

- ver bump ([a2a036c](https://github.com/ZoneMinder/pyzmNg/commit/a2a036c7b01b08adc8d3d85645317e8576d91ec8))
- rename project from pyzmv2 to pyzmNg in RTD config ([df09f17](https://github.com/ZoneMinder/pyzmNg/commit/df09f17c56019f5b03eb92d8468d272e68f47766))
- point RTD logo to logo/ and remove stale copy ([74f2fa1](https://github.com/ZoneMinder/pyzmNg/commit/74f2fa13375ebdf0ec7ad7c280ed71eaedf2f424))
- logo ([9c4777b](https://github.com/ZoneMinder/pyzmNg/commit/9c4777bcc501e99aa4cf86baf3041e4cb40fdb87))

## [2.3.3] - 2026-03-10

### Documentation

- update CHANGELOG for v2.3.3 ([a87806e](https://github.com/ZoneMinder/pyzmNg/commit/a87806e4568ad43ecb721fd6d50efd164448c357))
- rename zmNg/zmNinja to zmNinjaNG across all references ([9334fe6](https://github.com/ZoneMinder/pyzmNg/commit/9334fe65905aa11f6d6bdb850edbd4942364c3b8))
- fix resize default in StreamConfig table (800 → None) ([11e6cad](https://github.com/ZoneMinder/pyzmNg/commit/11e6cad4e9c60aeae5f060371ff4807744374adb))

### Features

- add profile field to Notification model ([098a0e4](https://github.com/ZoneMinder/pyzmNg/commit/098a0e4180d95f692f55e63ace3ee08ab8456f17))

### Miscellaneous

- ver bump ([9d270ee](https://github.com/ZoneMinder/pyzmNg/commit/9d270ee5889b1438223539a44f92f87c9eb2a95b))

## [2.3.2] - 2026-03-08

### Bug Fixes

- change StreamConfig.resize default from 800 to None ([ac18a2d](https://github.com/ZoneMinder/pyzmNg/commit/ac18a2da6a5396fb8f72ae1bbcae5acc6801b878))

### Documentation

- update CHANGELOG for v2.3.2 ([96f839d](https://github.com/ZoneMinder/pyzmNg/commit/96f839d9162414a267c5c351b83f4222394d74fc))
- add AGENTS.md with plan file hygiene instructions ([042bbbd](https://github.com/ZoneMinder/pyzmNg/commit/042bbbdaeed443c8512d6f9b921a85ae07fd99e5))

### Miscellaneous

- ver bump ([6cb97ce](https://github.com/ZoneMinder/pyzmNg/commit/6cb97ce156c7b235136819744218d51d610eafda))

## [2.3.1] - 2026-03-08

### Bug Fixes

- face_tpu default, shm namedtuple caching, api params copy, dead StreamConfig fields ([8ac5fa8](https://github.com/ZoneMinder/pyzmNg/commit/8ac5fa86fbe1645af7b2491470459bed6efaff15))
- DB connection leaks, auth URL separator, db.py port parsing ([6b6091c](https://github.com/ZoneMinder/pyzmNg/commit/6b6091c96e974fab292925eb540df4bee6cb2b80))
- serve/app.py — FIRST_NEW, original_shape, detector_config, DRY zones ([125256d](https://github.com/ZoneMinder/pyzmNg/commit/125256d25b3f31b3faf69ea1692eff760f2aba43))
- ignore_pattern should not short-circuit zone matching ([4f31fff](https://github.com/ZoneMinder/pyzmNg/commit/4f31fff9137ddaac589d0466f60715907bd6ad83))
- release face_dlib lock on exception (prevent deadlock) ([682f869](https://github.com/ZoneMinder/pyzmNg/commit/682f869d609491dc8f642e1332214da0e7e45b07))
- read max_lock_wait and max_processes from YAML config ([589eafc](https://github.com/ZoneMinder/pyzmNg/commit/589eafccb148bc18eeca8b8184f9820cbc69f21d))
- populate ModelConfig.options from YAML sequence items ([524503c](https://github.com/ZoneMinder/pyzmNg/commit/524503cbc8706d5ea2b9116b6d9aa6dbf46f19c0))
- handle YAML booleans in config parsing (true/false vs yes/no) ([d14b119](https://github.com/ZoneMinder/pyzmNg/commit/d14b119966a5096eb5a0aa076f44dc172abc4979))

### Documentation

- update CHANGELOG for v2.3.1 ([81f0e46](https://github.com/ZoneMinder/pyzmNg/commit/81f0e465a630ef66341adc39c3dfe64f92bfa388))

### Features

- client-side filtering for remote detection ([8704984](https://github.com/ZoneMinder/pyzmNg/commit/870498443c8265347443f871cf6985830d015ebc))
- include detection_types in wire format for remote filtering ([b000ede](https://github.com/ZoneMinder/pyzmNg/commit/b000edee120e4e76e0b869522b003a180b413208))

### Miscellaneous

- ver bump ([e4e335b](https://github.com/ZoneMinder/pyzmNg/commit/e4e335bc74975f1679bbda840a872abe1171633f))
- remove dead filter_past_detections wrapper ([1846e99](https://github.com/ZoneMinder/pyzmNg/commit/1846e99081c41ccddfc3d7eba0b8e8a29671ca79))

### Refactoring

- extract filter_past_per_type into standalone function ([081e2e5](https://github.com/ZoneMinder/pyzmNg/commit/081e2e53951ee31b9e2bf244e5d7602f9c552f24))
- server endpoints return raw detections, no filtering ([8c5a445](https://github.com/ZoneMinder/pyzmNg/commit/8c5a44598909ba2f7e8fc24d7dd7f70c8c8135bc))
- remove dead downscaling code and duplicate import from face_dlib ([c5a18f9](https://github.com/ZoneMinder/pyzmNg/commit/c5a18f9785c93b1b850affde73f17be647c2be47))

### Testing

- update e2e remote tests for thin server ([60b883b](https://github.com/ZoneMinder/pyzmNg/commit/60b883b2d4c4cad211589d930976cf8373a8094f))
- comprehensive config variant tests for local and remote modes ([79d28fb](https://github.com/ZoneMinder/pyzmNg/commit/79d28fbeb07deb073d81c1bba31cf7c492a4ada8))

## [2.3.0] - 2026-03-06

### Documentation

- update CHANGELOG for v2.3.0 ([370a118](https://github.com/ZoneMinder/pyzmNg/commit/370a1183263386128da751da7d5acf41a9108b91))
- add Notification model documentation to zm_client guide ([03a1d4b](https://github.com/ZoneMinder/pyzmNg/commit/03a1d4b09ad2bedda142381c1b579c46d845bb6e))

### Features

- add Notification model and ZMClient methods for push token registration ([ffeb58a](https://github.com/ZoneMinder/pyzmNg/commit/ffeb58a2fe073ffe6b71ff4befea35db84535929))

### Miscellaneous

- bump pyzm to 2.3.0 ([fd4f284](https://github.com/ZoneMinder/pyzmNg/commit/fd4f284c817b6900c9bdc0bc00d929b70aeb84d3))

### Refactoring

- lazy-fetch monitor dimensions for zone percent conversion ([035dd63](https://github.com/ZoneMinder/pyzmNg/commit/035dd630f36eb238124662f6172096d8831c1743))

## [2.2.0] - 2026-03-02

### Bug Fixes

- parse float zone coordinates from ZM 1.37+ ([f1948e8](https://github.com/ZoneMinder/pyzmNg/commit/f1948e88587c62704b014bd2e4224e71e155c9fc))

### Documentation

- update CHANGELOG for v2.2.0 ([a8b7b78](https://github.com/ZoneMinder/pyzmNg/commit/a8b7b78f5e171c03add0ac23fda9cb9a564cf3d0))
- document annotate() params and Event.save_objdetect() ([6a06113](https://github.com/ZoneMinder/pyzmNg/commit/6a061132fa5c9495f342a71575019549168fb3b8))

### Features

- add Event.save_objdetect() for writing detection artifacts ([7627ae9](https://github.com/ZoneMinder/pyzmNg/commit/7627ae951f723ac16f7f1381c0333c78d583009a))
- extend annotate() with polygons, write_conf, draw_error_boxes ([967aa8d](https://github.com/ZoneMinder/pyzmNg/commit/967aa8d48db3d55e1cbfc4974278a7e3faa26414))

### Miscellaneous

- docs ([23be59f](https://github.com/ZoneMinder/pyzmNg/commit/23be59ff7398bf407d490243e34ba763ec12a6ba))

## [2.1.9] - 2026-03-01

### Bug Fixes

- default convert_snapshot_to_fid to True ([44e418d](https://github.com/ZoneMinder/pyzmNg/commit/44e418d3738cf0506bdde10d759045f48fc8fda0))

### Documentation

- update CHANGELOG for v2.1.9 ([521ebe6](https://github.com/ZoneMinder/pyzmNg/commit/521ebe6013b88dab21b7902a0287b7e6486fa40d))

### Features

- accept both data.yaml and data.yml for YOLO datasets ([b3ca670](https://github.com/ZoneMinder/pyzmNg/commit/b3ca670525a6c14ffc32756333261441a35d678d))

### Miscellaneous

- bump version to v2.1.9 ([8454c0b](https://github.com/ZoneMinder/pyzmNg/commit/8454c0bb35c40485c0226bf85844a6c5e664952d))

## [2.1.8] - 2026-02-25

### Bug Fixes

- include logo in package for non-editable installs ([36d700d](https://github.com/ZoneMinder/pyzmNg/commit/36d700d96cd6f44f57d0f8ca94b4702f2a002d97))

### Documentation

- update CHANGELOG for v2.1.8 ([0bd7d75](https://github.com/ZoneMinder/pyzmNg/commit/0bd7d756c8fb8cb05e68991962fff2e75186c2bd))
- clarified not to use pypi for custom opencv installs ([54b3166](https://github.com/ZoneMinder/pyzmNg/commit/54b31661d7df22d4373643ac6cce54f20b0a172f))

### Miscellaneous

- bump version to v2.1.8 ([02e9467](https://github.com/ZoneMinder/pyzmNg/commit/02e94673bf231fc9e340c85d5689a0266580eff3))

## [2.1.7] - 2026-02-23

### Bug Fixes

- restore import path for existing projects and add class filtering ([3e57145](https://github.com/ZoneMinder/pyzmNg/commit/3e57145925aca29b535a5b3ef486bdcdb138b01b))

### Documentation

- update CHANGELOG for v2.1.7 ([90dce2e](https://github.com/ZoneMinder/pyzmNg/commit/90dce2e20c68bac86408a46e842c79fcf6418600))
- fix training guide discrepancies with codebase ([6a0e64b](https://github.com/ZoneMinder/pyzmNg/commit/6a0e64b8a22dd760e95783e1854835c64333635d))
- update training guide for annotation strategy and --correct workflow ([2f26b23](https://github.com/ZoneMinder/pyzmNg/commit/2f26b23fd5e54c5ebec1fd7a09ad3fee2fe0890d))
- update training guide for mode-based augmentation and UI changes ([618e44d](https://github.com/ZoneMinder/pyzmNg/commit/618e44d7ec1d08a0aff4e58691de18c9edd77b70))
- add testing section for fine-tuned models ([6951cf3](https://github.com/ZoneMinder/pyzmNg/commit/6951cf343ba87542224f481227f704111134bfc2))

### Features

- annotation guidance, bulk cleanup, and streamlined UI ([28ab194](https://github.com/ZoneMinder/pyzmNg/commit/28ab194bf70edfa12e875b114015f27dca717f39))
- headless --correct workflow for batch detect-and-retrain ([bd8d1b6](https://github.com/ZoneMinder/pyzmNg/commit/bd8d1b6bbcceaf863b5cf2f4cb9983a37a55cc00))
- collapsible step UI with green checkmarks and auto-ONNX export ([94e4b67](https://github.com/ZoneMinder/pyzmNg/commit/94e4b67137310d343fb1824eda8295c2157d04cf))
- mode-based augmentation for new_class vs refine fine-tuning ([e1bdb5d](https://github.com/ZoneMinder/pyzmNg/commit/e1bdb5d5f38642b27d9c23a5a1b66ff9bd442395))
- adaptive fine-tuning hyperparameters based on dataset size ([9d89075](https://github.com/ZoneMinder/pyzmNg/commit/9d890754b1ff49639b7927e6d4b2bfe309f53726))
- restore previous training results when reopening a project ([f0905e4](https://github.com/ZoneMinder/pyzmNg/commit/f0905e4cc81f03af767a229224beb2432627fd11))
- add test_finetuned_model example script ([567943e](https://github.com/ZoneMinder/pyzmNg/commit/567943ecad3c001a83cb3cc955a33b0347e6692c))

### Miscellaneous

- bump version to v2.1.7 ([7ecb2d3](https://github.com/ZoneMinder/pyzmNg/commit/7ecb2d3e92fc07ff3b7ce840c21c64ab427eb81c))

## [2.1.6] - 2026-02-22

### Bug Fixes

- add path traversal guards and replace ast.literal_eval ([d4a8cb3](https://github.com/ZoneMinder/pyzmNg/commit/d4a8cb3d72d207f104cb3cefe60f5c97d6e2f7de))
- clamp annotation coords and add auto-label confidence threshold ([780dbd8](https://github.com/ZoneMinder/pyzmNg/commit/780dbd8d7ae19216abb389d57e2d3f06fd8b16cf))
- stop persisting ZM password in plaintext ([84f80a1](https://github.com/ZoneMinder/pyzmNg/commit/84f80a1c9a4452dc70ae6185328eab4d0dd07a0c))
- batch size formula, add training resume, fix CSV parsing ([320a5e8](https://github.com/ZoneMinder/pyzmNg/commit/320a5e8761fbf2dc9dedcc24dfa734acdb527aba))
- fix NameError, inconsistent resize, and dead code in face_train_dlib ([6bfaa68](https://github.com/ZoneMinder/pyzmNg/commit/6bfaa68bb09c2ffec5794aa971114af48538e463))
- align streamlit version check with setup.py requirement ([7d3dc69](https://github.com/ZoneMinder/pyzmNg/commit/7d3dc6921301dfaed5924fdbb1452d5f046e3d14))
- move streamlit import to avoid breaking headless mode ([ae46723](https://github.com/ZoneMinder/pyzmNg/commit/ae467237eb613c441c938d69020ac9ec30bd6405))
- remove hardcoded developer IP from ZM browser default URL ([590a862](https://github.com/ZoneMinder/pyzmNg/commit/590a862ed751937b39da4f95667ab80a707e6b9a))
- fall back to Storage Id=1 when event's StorageId is invalid ([c9f81b2](https://github.com/ZoneMinder/pyzmNg/commit/c9f81b2b9b0bed8c2dc9e81c363eaf9b389394c6))

### Documentation

- update CHANGELOG for v2.1.6 ([f1a69fd](https://github.com/ZoneMinder/pyzmNg/commit/f1a69fd7f651d92639fd39e4bfe2af5fe31a6fed))

### Features

- add --max-per-class CLI option and fix Ultralytics 8.4.x compat ([3a212e0](https://github.com/ZoneMinder/pyzmNg/commit/3a212e031e896ea08104b0666cf5a411fdddc3e0))
- add bulk approve, undo, and image deletion in review ([c7c67e8](https://github.com/ZoneMinder/pyzmNg/commit/c7c67e873a1c83c4df6bf75d232ddcbcf8a24815))
- improve training UI with plain-English metrics and onboarding ([1469962](https://github.com/ZoneMinder/pyzmNg/commit/14699621caedb51099486f0925cee23f9977ec92))

### Miscellaneous

- pyzm bump ([d79f60c](https://github.com/ZoneMinder/pyzmNg/commit/d79f60c54ea59d9533d1797830ecab2d58b18342))

### Refactoring

- split app.py into phase-specific panel modules ([4199674](https://github.com/ZoneMinder/pyzmNg/commit/41996748a01ab7a7e7b125d61364d106a00d5039))
- simplify _event_path to use Storage table directly via StorageId ([d4b7108](https://github.com/ZoneMinder/pyzmNg/commit/d4b710826f032b7dbe35da5239e2f9480f25cb7e))

### Testing

- add pipeline and CLI tests, fill coverage gaps ([19a9bd3](https://github.com/ZoneMinder/pyzmNg/commit/19a9bd31cc2e6f1fd79a2fafed7877535de95d43))

## [2.1.5] - 2026-02-22

### Bug Fixes

- fall back to default Storage row when ZM_DIR_EVENTS missing ([cf4d442](https://github.com/ZoneMinder/pyzmNg/commit/cf4d4427010659c57df23ddfb1b3076ca6d354dc))
- handle StorageId=0 in _event_path by falling back to ZM_DIR_EVENTS ([03e71cb](https://github.com/ZoneMinder/pyzmNg/commit/03e71cbed3e84359ccadb70862571f7b4b3bf253))

### Documentation

- update CHANGELOG for v2.1.5 ([d94b15f](https://github.com/ZoneMinder/pyzmNg/commit/d94b15f5805908feaba068cfe6853407178d1e14))

## [2.1.4] - 2026-02-22

### Bug Fixes

- downgrade zm.conf warning to debug when explicit DB creds provided ([b6e0a97](https://github.com/ZoneMinder/pyzmNg/commit/b6e0a978ef6a19a5837bd7e8b18f878f708a8306))

### Documentation

- update CHANGELOG for v2.1.4 ([9103b6b](https://github.com/ZoneMinder/pyzmNg/commit/9103b6bb8f4084fdf61a6d970f9f3c34c5f903f4))
- expand face recognition install with BLAS and reinstall steps ([0a1594e](https://github.com/ZoneMinder/pyzmNg/commit/0a1594e2a9342fb2e2c9310a09214b32ec9830e7))
- took out some arch notes ([539b4ec](https://github.com/ZoneMinder/pyzmNg/commit/539b4ec20669d317ddeb8529c592266ff242179b))
- comprehensive accuracy and completeness audit of all guide pages ([785c65c](https://github.com/ZoneMinder/pyzmNg/commit/785c65cf78c160bad08dcfc58cd15ee30fda9055))
- move raw() section from events page to client page ([3ab58b4](https://github.com/ZoneMinder/pyzmNg/commit/3ab58b447b8a04e042ebf0e2659e8c8ee006fb85))
- add upgrading section for PyPI and source installs ([0d843c1](https://github.com/ZoneMinder/pyzmNg/commit/0d843c13750ae34c790fa1cf23636881027c2c0b))

### Features

- pass DB credentials through ZMClientConfig ([7324a65](https://github.com/ZoneMinder/pyzmNg/commit/7324a651474da32218643796227b9662b64a7248))

### Miscellaneous

- ver bump ([5f9ee66](https://github.com/ZoneMinder/pyzmNg/commit/5f9ee66a60f8ae98af37f8ac1a5b4bcb11b2ddda))

### Refactoring

- merge legacy ML implementations with backend adapters ([#23](https://github.com/ZoneMinder/pyzmNg/issues/23)) ([583525a](https://github.com/ZoneMinder/pyzmNg/commit/583525a2f0757507d105901470203e2bc9cb4a3e))

## [2.1.3] - 2026-02-20

### Bug Fixes

- auto-detect movement mode from control profile capabilities ([55778ca](https://github.com/ZoneMinder/pyzmNg/commit/55778ca9656094f389b2706db4aeefed015d99b9))
- read version from file to avoid pydantic import on RTD ([a559941](https://github.com/ZoneMinder/pyzmNg/commit/a5599411b60924c4c93f3452eeb01f3ac40ad9d2))

### Documentation

- update CHANGELOG for v2.1.3 ([58bb8fd](https://github.com/ZoneMinder/pyzmNg/commit/58bb8fdf34771fa1d9b7c2f6c7cca0535092751e))
- restructure sidebar into Getting Started, ZM API, and ML sections ([f5665d1](https://github.com/ZoneMinder/pyzmNg/commit/f5665d19e68fee42f41edb0003579cd57dd5cc49))

### Miscellaneous

- ver bump ([a4a1c8f](https://github.com/ZoneMinder/pyzmNg/commit/a4a1c8f764a8d27d2af05a1f8a5d7122fa2e6b6d))

## [2.1.2] - 2026-02-19

### Bug Fixes

- read version dynamically from pyzm.__version__ in conf.py ([7d349a0](https://github.com/ZoneMinder/pyzmNg/commit/7d349a0e00af8d1e23b9d31000a06c232d6c9e1d))

### Documentation

- update CHANGELOG for v2.1.2 ([0bb5f2e](https://github.com/ZoneMinder/pyzmNg/commit/0bb5f2eef12da0c00c791ca6069c6ee129a545e3))
- added documentation notes and es reliance ([771a931](https://github.com/ZoneMinder/pyzmNg/commit/771a931cbc1cc2a62f666988c34a57adc583072e))
- fix inaccuracies and gaps across documentation ([8af47cc](https://github.com/ZoneMinder/pyzmNg/commit/8af47cc74c4ab13dfbbc699f3c7cba3fe62dfa62))

### Features

- add raw() method to all ZM API model objects ([ba77844](https://github.com/ZoneMinder/pyzmNg/commit/ba77844a3a20915fca6050636257fe6558dc8229))

### Miscellaneous

- bump version to v2.1.2 ([a752740](https://github.com/ZoneMinder/pyzmNg/commit/a7527402ee5f13f36b98283c97823d5a1b76ebfc))

## [2.1.1] - 2026-02-18

### Documentation

- update CHANGELOG for v2.1.1 ([0fd7981](https://github.com/ZoneMinder/pyzmNg/commit/0fd7981d5238f01b2a03be6bb44ff26d97873ac9))
- fix remote.py docstring to show URL mode as default ([312e667](https://github.com/ZoneMinder/pyzmNg/commit/312e667726d8a81636e8af036b0bf2d289a6b758))
- add RTD links to all examples ([3e7e455](https://github.com/ZoneMinder/pyzmNg/commit/3e7e455d2edf1f812d1c4e0e5137f2052a6a037d))
- simplify examples, add URL mode to remote.py ([3110ec1](https://github.com/ZoneMinder/pyzmNg/commit/3110ec17de45bbb5d939f39b782200ff657d4208))

### Features

- accept /login when auth disabled, add --debug flag ([cff3151](https://github.com/ZoneMinder/pyzmNg/commit/cff3151133cefb3e11ec7dc5feeeed9b90474bf7))
- change default gateway_mode from "image" to "url" ([8d2b675](https://github.com/ZoneMinder/pyzmNg/commit/8d2b67591b1faf7e0cd4da88ac9cedf010c713e0))

### Miscellaneous

- bump version to v2.1.1 ([05fac76](https://github.com/ZoneMinder/pyzmNg/commit/05fac761af125ee858bacc394a7b4d1c12017b53))

## [2.1.0] - 2026-02-18

### Bug Fixes

- download model weights to project_dir, not CWD ([19aef17](https://github.com/ZoneMinder/pyzmNg/commit/19aef179420267a30a26449a90b08f89015552d0))
- use single file uploader to avoid duplicate uploads ([ee77049](https://github.com/ZoneMinder/pyzmNg/commit/ee770493ad5f4123c197a825f677243d7fca2167))
- clarify why images are needed for regrouping ([4247c55](https://github.com/ZoneMinder/pyzmNg/commit/4247c559f1761b8036da2776266ab767699612c4))
- explain auto-detect purpose and hide when not useful ([be796f7](https://github.com/ZoneMinder/pyzmNg/commit/be796f7b2bd895c9be40472ac52cb587a26efd57))
- fix project load rerun loop and improve layout alignment ([a406802](https://github.com/ZoneMinder/pyzmNg/commit/a406802127c6b107ea191184c4d82bbe1946a38a))
- use media file manager for canvas background images ([8e9b7f2](https://github.com/ZoneMinder/pyzmNg/commit/8e9b7f20f9063c0cd76306ff0dbf1c7e2408c50d))
- shim image_to_url for streamlit-drawable-canvas compat ([e360eb2](https://github.com/ZoneMinder/pyzmNg/commit/e360eb2d7c8d5475b5f12f277ea1efa0dd8e712b))
- fix upload rerun loop and show next steps after upload ([7e6a8a0](https://github.com/ZoneMinder/pyzmNg/commit/7e6a8a00387f896c59ecb4f5287da8a344c3707e))
- use native Streamlit dark theme instead of injected CSS ([ce1659f](https://github.com/ZoneMinder/pyzmNg/commit/ce1659fef77ec73ad8afffe6cc0862e336b3bf50))
- scan individual model files, auto-populate classes from ONNX ([900399d](https://github.com/ZoneMinder/pyzmNg/commit/900399d2a30a3f5233de77229759cf1558088c94))
- use single model for auto-detect, redesign UI flow ([de5e9b8](https://github.com/ZoneMinder/pyzmNg/commit/de5e9b834412c00770ad7f747d3fa6663974f338))

### Documentation

- update CHANGELOG for v2.1.0 ([1e755fd](https://github.com/ZoneMinder/pyzmNg/commit/1e755fd1e2963855d45c9992a689920f4a3ce097))
- document all new ZMClient API methods in quickstart ([78e2b7e](https://github.com/ZoneMinder/pyzmNg/commit/78e2b7e617475dead1f52e1801058b50dff65542))
- add standalone logging guide, fix stale url= references ([82450d9](https://github.com/ZoneMinder/pyzmNg/commit/82450d97a4f5c3f1343f080fa3742b2bed492eb6))
- add BirdNET to detection guide and feature list ([7186b58](https://github.com/ZoneMinder/pyzmNg/commit/7186b5831669988291e1905264c7615320666208))
- update birdnet and optional deps for venv install paths ([fa81958](https://github.com/ZoneMinder/pyzmNg/commit/fa81958fab5981ee8ca2d0cec1402e4522b9e213))
- update RTD logo to match new logo ([cd64bdb](https://github.com/ZoneMinder/pyzmNg/commit/cd64bdb3fd05401bd545986a7b43e3b4bcd1da17))
- add Coral EdgeTPU deprecation note with pycoral[#149](https://github.com/ZoneMinder/pyzmNg/issues/149) link ([5022a73](https://github.com/ZoneMinder/pyzmNg/commit/5022a7319227124d7f8b5948959524981f5b68e4))
- add training guide and update install instructions for extras ([f820cee](https://github.com/ZoneMinder/pyzmNg/commit/f820cee8bf14dbfdbd8423d24c1c9c89cd84e713))
- link zmNg to ReadTheDocs instead of GitHub ([0ecced5](https://github.com/ZoneMinder/pyzmNg/commit/0ecced54a289d54222da458fa89c4983982d20eb))

### Features

- add OOP resource methods on Monitor/Event and PTZ control ([f2ea43c](https://github.com/ZoneMinder/pyzmNg/commit/f2ea43ca8f0ce58229b16431dd9d3bba826abb36))
- add missing ZM API features to ZMClient ([5f88385](https://github.com/ZoneMinder/pyzmNg/commit/5f883852bfa2889bb4a6619a30bd93e4afb842fc))
- add Detector.detect_audio() and BirdNET examples ([ed77522](https://github.com/ZoneMinder/pyzmNg/commit/ed775229b24eb708f8f207873f31062da603d6bb))
- add BirdNET audio bird recognition backend ([14771da](https://github.com/ZoneMinder/pyzmNg/commit/14771daaf9527acea2249f64eff87e53d0f1e256))
- use shared venv instead of --break-system-packages ([05645cd](https://github.com/ZoneMinder/pyzmNg/commit/05645cda7c60c441faae3da61c767a3003ead98f))
- add headless CLI training pipeline ([d6df249](https://github.com/ZoneMinder/pyzmNg/commit/d6df249bf51b512093b47af1a77e99823192da8f))
- UI polish, MPS support, folder picker, and docs ([cf7b9a3](https://github.com/ZoneMinder/pyzmNg/commit/cf7b9a39cd37b0017121b20537601cf29f7a9539))
- grid review UI, recursive ONNX model scan, and local import ([ab54b78](https://github.com/ZoneMinder/pyzmNg/commit/ab54b78bbab5afe88dfda6822e5dec8a52134847))
- remove Upload phase, add date pickers, and UX improvements ([d32ddd0](https://github.com/ZoneMinder/pyzmNg/commit/d32ddd0356d3d3e82a74b4d0f15e54e5e54b6859))
- verification-based review workflow and UX improvements ([fb2e349](https://github.com/ZoneMinder/pyzmNg/commit/fb2e349789700e2240fe180e750c35d7bfdc3ab1))
- skip training for remap-only projects ([b2e5815](https://github.com/ZoneMinder/pyzmNg/commit/b2e58155f28c1418cbbe8f702d18f438b5619adc))
- labeled annotations, color-coded boxes, min 2 images ([808e304](https://github.com/ZoneMinder/pyzmNg/commit/808e3047d1d0418e4bec69f7186e64cb4e5780a9))
- add class grouping and dark UI theme ([8bac331](https://github.com/ZoneMinder/pyzmNg/commit/8bac331dcb2b495d4515e13f2891181d7276826e))
- add YOLO fine-tuning training module (pyzm[train]) ([b47fbab](https://github.com/ZoneMinder/pyzmNg/commit/b47fbab08353c4d7d8111871e18ab7af0cc84e1e))

### Miscellaneous

- switch setup.py to find_packages(), clean up install docs ([4521063](https://github.com/ZoneMinder/pyzmNg/commit/45210631ee7a01d4b3e25af6dceb90a1a00f2eed))
- gitignore YOLO .pt weight files ([dc7ac09](https://github.com/ZoneMinder/pyzmNg/commit/dc7ac09dd16a6a4140e7902414e0d957ff5eb0c9))
- new logo ([764653f](https://github.com/ZoneMinder/pyzmNg/commit/764653f708777fbf63a186a9d21aa2c1fb42f81e))
- remove balloons animation from training complete ([84077f1](https://github.com/ZoneMinder/pyzmNg/commit/84077f12bd6824ab55149fadb07787f3a8f2562c))
- consolidate logo, add RTD logo, slim docs dependencies ([4062f09](https://github.com/ZoneMinder/pyzmNg/commit/4062f09afa4190c16a61db5aecf62e350ac5c93f))
- replace deprecated use_container_width with width ([a57e490](https://github.com/ZoneMinder/pyzmNg/commit/a57e490ce1097b9ca8640d805e63762455fa5c32))

### Refactoring

- remove all pre-v2 legacy code ([3a2633e](https://github.com/ZoneMinder/pyzmNg/commit/3a2633ede1863f6911eb69e54832d8a6bdac5f49))
- rename ZMClient url= to apiurl=, remove auto-append ([f8acc72](https://github.com/ZoneMinder/pyzmNg/commit/f8acc7210a5a39da34449f28835673ea8a1b5a6e))
- adaptive upload+label flow based on class types ([24f2a1e](https://github.com/ZoneMinder/pyzmNg/commit/24f2a1eed6758916d1185223ff18f38c7958b724))
- merge auto-detect into label step, simplify flow ([c77e7e1](https://github.com/ZoneMinder/pyzmNg/commit/c77e7e185164bbabf4286fad3b4509e07da34ef0))

### revert

- remove label_map remap-only shortcut ([8724836](https://github.com/ZoneMinder/pyzmNg/commit/8724836eae2a393f3dacfeda36904858b7661f0f))

## [2.0.7] - 2026-02-15

### Documentation

- update CHANGELOG for v2.0.7 ([1566872](https://github.com/ZoneMinder/pyzmNg/commit/1566872faf73e50f7f5e93e43254ccdb7a1d4016))
- update YOLO model references to match actual disk layout ([599097f](https://github.com/ZoneMinder/pyzmNg/commit/599097fe5cd05e295cf9910efc1e11a66355aa8d))
- fix incorrect defaults and YAML keys in detection/serve guides ([57710ce](https://github.com/ZoneMinder/pyzmNg/commit/57710cefe29c78ec6ad4da82bd7ed0dae6cff6d9))

### Miscellaneous

- bump version to v2.0.7 ([a7bf0f3](https://github.com/ZoneMinder/pyzmNg/commit/a7bf0f3a45f8524458fd5d7f665f4dce2f0154be))

## [2.0.6] - 2026-02-15

### Bug Fixes

- detect near-zero garbled e2e output in YOLO26 ONNX models ([3e39906](https://github.com/ZoneMinder/pyzmNg/commit/3e39906185c5425c7193cfe6028811aedc307862))

### Documentation

- update CHANGELOG for v2.0.6 ([8d7ffa8](https://github.com/ZoneMinder/pyzmNg/commit/8d7ffa8490ab481eb39786b743e240c83693d4f3))
- clarify that CHANGELOG is not to be touched ([f898ffc](https://github.com/ZoneMinder/pyzmNg/commit/f898ffc02db4dd96f2b07a7d2c506c43320d9104))
- add per-type overrides section and remove stale "legacy" wording ([a72da12](https://github.com/ZoneMinder/pyzmNg/commit/a72da12b1fb3893e8e8ffcbd6dafc0f4229f8215))
- add --pyzm-debug to EventStartCommand example ([86a8481](https://github.com/ZoneMinder/pyzmNg/commit/86a84819c5df20e05516a37c66bedc35178b28be))

### Features

- per-type config overrides and processor logging ([0a41321](https://github.com/ZoneMinder/pyzmNg/commit/0a4132100ddc5e7787fdd150acf54ca09f518e88))

### Miscellaneous

- bump version to v2.0.6 ([8973b29](https://github.com/ZoneMinder/pyzmNg/commit/8973b294f7595eb53106c33522289181581b1f59))
- clarified this is a rewrite ([d045258](https://github.com/ZoneMinder/pyzmNg/commit/d045258516e09929641a286f57c5c4dfa8338125))

### Refactoring

- unify logger hierarchy, remove ZMLog and setup_logging ([bb4ca52](https://github.com/ZoneMinder/pyzmNg/commit/bb4ca527b545df04f129e4deb4d59be56de2142a))

## [2.0.5] - 2026-02-15

### Bug Fixes

- add confidence tiebreak and FIRST_NEW strategy ([c0973be](https://github.com/ZoneMinder/pyzmNg/commit/c0973be1d4edf4cab016a4082d20d25bdcaef8c2))

### Documentation

- update CHANGELOG for v2.0.5 ([677f1a7](https://github.com/ZoneMinder/pyzmNg/commit/677f1a72b908cc90787061d9ad3eb299b0e5a866))
- update guides for upstream fixes ([1996662](https://github.com/ZoneMinder/pyzmNg/commit/199666217a6366f1bf1a9cf87afe40fe8f77a9a2))

### Features

- add version bump option when tag already exists ([94bf651](https://github.com/ZoneMinder/pyzmNg/commit/94bf651bf45f310994d00b6b851a7f578f0d6839))
- add ZM-native logging via setup_zm_logging(), drop SQLAlchemy ([ee6d739](https://github.com/ZoneMinder/pyzmNg/commit/ee6d7394368c836239f864a639616b94cdd28041))
- add session-level lock interface for EdgeTPU ([4d59d82](https://github.com/ZoneMinder/pyzmNg/commit/4d59d82dfbb6afcd2cf704e4a35571af05aadc7e))
- support ignore_pattern in zone filtering ([5c66d3f](https://github.com/ZoneMinder/pyzmNg/commit/5c66d3fcf087fecad1eb2981dd2d706f4310e96d))
- add event_frames() for per-frame metadata ([f52d358](https://github.com/ZoneMinder/pyzmNg/commit/f52d35811a61d06cc99ce417a514d9076d202471))
- add analysis_fps, bandwidth to MonitorStatus ([607d720](https://github.com/ZoneMinder/pyzmNg/commit/607d72094e261adf8fce5b82290e361456b16bc1))

### Miscellaneous

- bump version to v2.0.5 ([56003ad](https://github.com/ZoneMinder/pyzmNg/commit/56003ad933f7845ccd1c43174e9ce60be86c0baa))

## [2.0.4] - 2026-02-14

### Bug Fixes

- add ZM 1.36.34 SharedData struct layout (768 bytes) ([600768f](https://github.com/ZoneMinder/pyzmNg/commit/600768f6c360cc0649b624116e961d0d7126ee20))

### Documentation

- update CHANGELOG for v2.0.4 ([ab3eb45](https://github.com/ZoneMinder/pyzmNg/commit/ab3eb45165817c57a70d78f4d493986b5cc8ff78))

### Features

- add ZoneMinder live E2E tests and fix events filter bug ([26d1ecd](https://github.com/ZoneMinder/pyzmNg/commit/26d1ecd01b8348ffe266db83254e1ec620374480))

### Miscellaneous

- remove unused make_package.sh ([b6d2218](https://github.com/ZoneMinder/pyzmNg/commit/b6d2218a6181629c438cd1da60bda89117b023ce))
- ver bump ([b52bc2e](https://github.com/ZoneMinder/pyzmNg/commit/b52bc2e85c2d195f2f9609c713117e2413f95533))

## [2.0.3] - 2026-02-14

### Bug Fixes

- skip commits starting with https in changelog ([8436c5c](https://github.com/ZoneMinder/pyzmNg/commit/8436c5ce08a24df5cf37c8f0e5d91031c1ca37c3))
- add native YOLO26 end-to-end output parsing with pre-NMS fallback ([575247b](https://github.com/ZoneMinder/pyzmNg/commit/575247b98cfd1c795f4f0fa938a51b37a998ef5f))
- letterbox preprocessing and xyxy coord format for ONNX YOLO models ([96198d5](https://github.com/ZoneMinder/pyzmNg/commit/96198d5670d042ec6081205f4fe1415883cfe347))
- eagerly load backends in _ensure_pipeline() for serve ([445b745](https://github.com/ZoneMinder/pyzmNg/commit/445b74507918051291e3c425db7a9a59c3196050))
- add sphinx_rtd_theme to docs requirements and _static dir ([5ac9bf2](https://github.com/ZoneMinder/pyzmNg/commit/5ac9bf20a7e4f2eb2781b36e024affae15c0b90d))
- restore pyzm.ml.alpr and pyzm.ml.face in setup.py ([260f666](https://github.com/ZoneMinder/pyzmNg/commit/260f66679db1e2ba96aad68ac47c9e26983d9e9b))
- handle non-UTF-8 bytes when decoding shared memory strings ([4ba0ee5](https://github.com/ZoneMinder/pyzmNg/commit/4ba0ee502d7a2ab9644b7d869020df32d8eab5c4))
- don't skip file/console logging when DB reflection fails ([de16b5d](https://github.com/ZoneMinder/pyzmNg/commit/de16b5daed8f34475da74fa039b3669278ce8a89))
- strip whitespace from stream parameter to handle non-breaking spaces ([3874a26](https://github.com/ZoneMinder/pyzmNg/commit/3874a26fce03d3837062d33949810bf7edf08636))
- warn when OpenCV version is too old for ONNX YOLOv26 models ([a913280](https://github.com/ZoneMinder/pyzmNg/commit/a913280643d0480bd5a88af5b2ae15eec35cf329))
- apply defaults for unset env vars and handle missing zm.conf gracefully ([47a8cea](https://github.com/ZoneMinder/pyzmNg/commit/47a8ceaf506a7f08b5da5446bebaab85931329c2))
- fall back to CPU when CUDA backend is unavailable for YOLO inference ([0223dd1](https://github.com/ZoneMinder/pyzmNg/commit/0223dd1482c3fed0a89da28804bd082fe0c8c3e9))
- prefix all log messages with model name for clarity ([84e6574](https://github.com/ZoneMinder/pyzmNg/commit/84e6574c4d045466591e296178a8c0d457465121))
- expose lock_name on wrapper classes for dedup logic ([8db190a](https://github.com/ZoneMinder/pyzmNg/commit/8db190a41d10c69931b95e5efa3fb2f2d59abc5a))
- prevent deadlock when multiple models share the same GPU lock ([2a84e90](https://github.com/ZoneMinder/pyzmNg/commit/2a84e90531ac60cb2f12f52b3b3ef90758088a35))
- Later versions of OpenCV have changed format for layers ([271d111](https://github.com/ZoneMinder/pyzmNg/commit/271d111c02b208e53b8cd06aeba60862c2508067))

### Documentation

- update CHANGELOG for v2.0.3 ([9be2ade](https://github.com/ZoneMinder/pyzmNg/commit/9be2ade821241a9151e1d3f00cbe1544c7caa4c1))
- update CHANGELOG for v2.0.3 ([8762414](https://github.com/ZoneMinder/pyzmNg/commit/8762414c7c0de2ee63494820728e133fdd7534e5))
- add developer release notes and --skip-pypi flag ([c726bce](https://github.com/ZoneMinder/pyzmNg/commit/c726bcefdf6b4c40cbe61bc5b04375c1f3b573c7))
- expand sidebar navigation to show subsection indicators ([09c4948](https://github.com/ZoneMinder/pyzmNg/commit/09c494816440ac0eb531dc751e862b0db5103672))
- specify OpenCV 4.13+ requirement for ONNX YOLO models ([407422d](https://github.com/ZoneMinder/pyzmNg/commit/407422d73d429ebe962c6cd53053193caa8e9451))
- link README installation section to RTD guide ([65f67dd](https://github.com/ZoneMinder/pyzmNg/commit/65f67dd563378b7306581aab9f8a3f128fd02c67))
- add installation guide with --break-system-packages note ([b4f15d9](https://github.com/ZoneMinder/pyzmNg/commit/b4f15d9c13e549b388d4fa928df7af5fb8fb99f2))
- fix ES link to point to v7+ RTD ([5e095c6](https://github.com/ZoneMinder/pyzmNg/commit/5e095c6e425f0261720b9e20f658cc38bd6aa661))
- add ES v7+ and zmNg to sidebar ([6bba6e9](https://github.com/ZoneMinder/pyzmNg/commit/6bba6e92c447f745ec686960920a79e8fa33dd97))
- auto-update copyright year in Sphinx config ([c958458](https://github.com/ZoneMinder/pyzmNg/commit/c95845808b1d8815ced9f2d50520074c6946451f))
- add related projects section with ES, zmNg, and zmNinja links ([6e9cdc7](https://github.com/ZoneMinder/pyzmNg/commit/6e9cdc7f1fa65728de2e71fab831370d6d6dd87c))
- add testing guide to README and RTD ([a3706cf](https://github.com/ZoneMinder/pyzmNg/commit/a3706cf039c0d432343c3ed4f63fc5b2bf5fc59b))
- fix EventStartCommand location in serve.rst ([1577fe2](https://github.com/ZoneMinder/pyzmNg/commit/1577fe22bbc67a85330d8b173e76bb1aee657a4c))
- point README to pyzmv2.readthedocs.io ([87ecbf1](https://github.com/ZoneMinder/pyzmNg/commit/87ecbf13e2ad2e76ef74b49fce6de12ea6aefbaf))
- fix ReadTheDocs build for pyzm.serve autodoc ([a6ab684](https://github.com/ZoneMinder/pyzmNg/commit/a6ab684d3ce3b76e18252f89a383cbaa16331d40))
- clarified never to hit ZM ([6a54eae](https://github.com/ZoneMinder/pyzmNg/commit/6a54eae62b706bc6be96321145547f8097543ce4))

### Features

- add yolo11n, yolo11s, yolo26n, yolo26s model presets ([2843619](https://github.com/ZoneMinder/pyzmNg/commit/2843619436c2b74326c97ef150d5d207a31b9a31))
- add --models all lazy loading and overhaul serve docs ([4596f63](https://github.com/ZoneMinder/pyzmNg/commit/4596f6339c8e489a41db867e8aed65b75c7af5a8))
- add URL-mode remote detection for pyzm.serve ([297149d](https://github.com/ZoneMinder/pyzmNg/commit/297149dfaa618dfeb56e729cbe0b64e24e243bd6))
- add pyzm.serve remote ML detection server and Detector gateway mode ([8ee09bf](https://github.com/ZoneMinder/pyzmNg/commit/8ee09bff22d9e862b1bc21f0f97aabfde3f06ac8))
- wire up missing config fields and past-detection filtering ([5948937](https://github.com/ZoneMinder/pyzmNg/commit/5948937cdcb9d91dca6cc5c39aa49118972db1fd))
- add ZMClient.event_path() and fix setup.py module list ([c3e362c](https://github.com/ZoneMinder/pyzmNg/commit/c3e362cd86192d1c1ade24cc27ed4f8a31b51359))
- pyzm v2 rewrite — Pydantic models, new ML pipeline, ZM API client ([b28a7a0](https://github.com/ZoneMinder/pyzmNg/commit/b28a7a0c86254509829116ecab470a6c8cce200c))
- add ZM 1.38 SharedData struct support with size-based auto-detection ([7ee4e0b](https://github.com/ZoneMinder/pyzmNg/commit/7ee4e0b55b37b7a57be7b487c8d62aa11ae9b360))
- add ONNX model support to Yolo class via OpenCV DNN ([8608afe](https://github.com/ZoneMinder/pyzmNg/commit/8608afe49b79a3a3e86c09cfb95d7e68bd9c3032))

### Miscellaneous

- add release tooling (git-cliff + make_release.sh) and fix CLAUDE.md ([1bb0aa9](https://github.com/ZoneMinder/pyzmNg/commit/1bb0aa96c9cb34be73349baded2ecafd5f044025))
- update package URLs, modernize build, bump to 2.0.1 ([957384a](https://github.com/ZoneMinder/pyzmNg/commit/957384a475ad9f8b9a2d29944bff2e98a70d3e48))
- bump version to 0.4.1 ([1facaf1](https://github.com/ZoneMinder/pyzmNg/commit/1facaf1dec2cc96facb3d967d8c067c523837d39))
- bump version to 0.4.0 ([d36120a](https://github.com/ZoneMinder/pyzmNg/commit/d36120a4766a0675ea5f7f9a09ac6e82c9c2da06))
- CLAUDE.md first version ([7a0e5f8](https://github.com/ZoneMinder/pyzmNg/commit/7a0e5f8f354884a59928d464d7d4982c716b3301))
- ver bump ([f16a30d](https://github.com/ZoneMinder/pyzmNg/commit/f16a30db13c13fcdea24c787f7a3fe492d2300b8))

### Refactoring

- remove model presets, resolve all names from disk ([95e7fe2](https://github.com/ZoneMinder/pyzmNg/commit/95e7fe237a270152dfad947714698d8a256c5bf1))
- update template_fill to use ${key} syntax instead of legacy {{key}} ([e034833](https://github.com/ZoneMinder/pyzmNg/commit/e03483331d682de48fb2adce7fed850d44b6e796))
- switch read_config/get from ConfigParser to YAML ([43e9ef7](https://github.com/ZoneMinder/pyzmNg/commit/43e9ef78c55ce8546bdff52744c54b725bd9481a))
- split Yolo into YoloDarknet and YoloOnnx subclasses ([a8f60ec](https://github.com/ZoneMinder/pyzmNg/commit/a8f60ec57c28925f4b3931848847d326ae30d1a8))
- remove direct ultralytics backend, use ONNX via OpenCV DNN ([07de62b](https://github.com/ZoneMinder/pyzmNg/commit/07de62b8e33df0c3a630ea2946cad1815d837a00))

### Testing

- add 89 e2e tests covering every objectconfig feature ([13b578d](https://github.com/ZoneMinder/pyzmNg/commit/13b578dca4430d15db3ad7a7b0d31b5318bd2147))
<!-- generated by git-cliff -->
