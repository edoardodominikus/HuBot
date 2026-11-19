# Specification evidence and remaining checks

The supplied kit screenshot identifies SO-ARM101 follower assemblies, 12 V servos, and 12 V, 8 A power adapters. Edoardo confirmed one connected arm and the actual adapter output of 12 V, 8 A. The servo model and gearing text supplied afterward reproduces the standard SO101 documentation. It does not establish the suffix or electrical variant on each physical servo label.

Read-only model number checks now pass at all six expected addresses, IDs 1 through 6. Each reports 777, which matches the installed LeRobot and Rustypot definition for `sts3215`, and firmware 3.10. This verifies the expected bus responses. Model numbers cannot prove physical joint mapping, gearing, voltage variant, secure mounting, usable joint travel or calibration. No such physical properties were marked verified automatically.

There are both 12 V and 7.4 V ST3215 variants. Waveshare distinguishes them in its specification table. Do not infer voltage compatibility from the generic name alone. Check actual servo labels or the exact supplier part specification before applying motor power. No motor power, torque or physical configuration is changed by our software installation.

Sources consulted:

1. https://huggingface.co/docs/lerobot/so101
2. https://docs.waveshare.com/ST3215_Servo
3. https://ftservo.github.io/ftservo-wiki/en/products/models/st-3215-c018/main/
4. https://docs.rs/rustypot/1.13.1/rustypot/servo/feetech/sts3215/index.html

The FEETECH model page itself flags differences between catalog and attached datasheet voltage ranges. Therefore no generic voltage range or maximum speed from a catalog is used as this arm's operating safety envelope. Motion settings remain null pending matching part documentation and physical calibration.
