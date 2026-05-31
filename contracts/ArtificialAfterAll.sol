// SPDX-License-Identifier: MIT
// Copyright Han, 2026
pragma solidity ^0.8.34;

//
//   █████╗ ██████╗ ████████╗██╗███████╗██╗ ██████╗██╗ █████╗ ██╗
//  ██╔══██╗██╔══██╗╚══██╔══╝██║██╔════╝██║██╔════╝██║██╔══██╗██║
//  ███████║██████╔╝   ██║   ██║█████╗  ██║██║     ██║███████║██║
//  ██╔══██║██╔══██╗   ██║   ██║██╔══╝  ██║██║     ██║██╔══██║██║
//  ██║  ██║██║  ██║   ██║   ██║██║     ██║╚██████╗██║██║  ██║███████╗
//  ╚═╝  ╚═╝╚═╝  ╚═╝   ╚═╝   ╚═╝╚═╝     ╚═╝ ╚═════╝╚═╝╚═╝  ╚═╝╚══════╝
//
//   █████╗ ███████╗████████╗███████╗██████╗      █████╗ ██╗     ██╗     ██████
//  ██╔══██╗██╔════╝╚══██╔══╝██╔════╝██╔══██╗    ██╔══██╗██║     ██║     ██  ██
//  ███████║█████╗     ██║   █████╗  ██████╔╝    ███████║██║     ██║     ██████
//  ██╔══██║██╔══╝     ██║   ██╔══╝  ██╔══██╗    ██╔══██║██║     ██║
//  ██║  ██║██║        ██║   ███████╗██║  ██║    ██║  ██║███████╗███████╗
//  ╚═╝  ╚═╝╚═╝        ╚═╝   ╚══════╝╚═╝  ╚═╝    ╚═╝  ╚═╝╚══════╝╚══════╝
//
//  A compressed neural network embedded in Ethereum bytecode, mapping
//  a finite latent space into 256 standalone contracts, with built-in
//  ownership and marketplace behavior.
//
//  ■ ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
//  Inference Engine
//  ■ ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

library FixedPointMath {

    function denseLayerWithBias(
        int256[] memory input,
        int256[] memory output,
        bytes memory weight,
        bytes memory bias,
        uint256 inSize,
        uint256 outSize
    ) internal pure {
        assembly {
            let inputPtr := add(input, 32)
            let outputPtr := add(output, 32)
            let weightPtr := add(weight, 32)
            let biasPtr := add(bias, 32)
            let inSize4 := and(inSize, not(3))

            let oAddr := outputPtr
            for { let o := 0 } lt(o, outSize) { o := add(o, 1) } {
                let acc := 0
                let wAddr := add(weightPtr, mul(o, inSize))
                let wEnd := add(wAddr, inSize4)
                let iAddr := inputPtr

                for { } lt(wAddr, wEnd) { } {
                    let wWord := mload(wAddr)
                    acc := add(acc, mul(signextend(0, byte(0, wWord)), mload(iAddr)))
                    acc := add(acc, mul(signextend(0, byte(1, wWord)), mload(add(iAddr, 32))))
                    acc := add(acc, mul(signextend(0, byte(2, wWord)), mload(add(iAddr, 64))))
                    acc := add(acc, mul(signextend(0, byte(3, wWord)), mload(add(iAddr, 96))))
                    wAddr := add(wAddr, 4)
                    iAddr := add(iAddr, 128)
                }
                for { let i := inSize4 } lt(i, inSize) { i := add(i, 1) } {
                    acc := add(acc, mul(
                        signextend(0, byte(0, mload(add(weightPtr, add(mul(o, inSize), i))))),
                        mload(add(inputPtr, mul(i, 32)))
                    ))
                }

                acc := add(acc, mul(signextend(0, byte(0, mload(add(biasPtr, o)))), 128))
                if slt(acc, 0) { acc := 0 }
                mstore(oAddr, acc)
                oAddr := add(oAddr, 32)
            }
        }
    }

    function transposedConv2dFused(
        int256[] memory input,
        int256[] memory output,
        bytes memory weight,
        uint256 biasWord,
        uint256 inCh,
        uint256 outCh,
        uint256 inH,
        uint256 inW
    ) internal pure {
        uint256 outH = inH * 2;
        uint256 outW = inW * 2;

        assembly {
            let inputPtr := add(input, 32)
            let outputPtr := add(output, 32)
            let weightPtr := add(weight, 32)
            let inHW := mul(inH, inW)
            let outHW := mul(outH, outW)
            let outHW32 := mul(outHW, 32)

            let totalBytes := mul(mul(outCh, outHW), 32)
            calldatacopy(outputPtr, calldatasize(), totalBytes)

            let icWStride := mul(outCh, 16)

            for { let ic := 0 } lt(ic, inCh) { ic := add(ic, 1) } {
                let icInputBase := add(inputPtr, mul(mul(ic, inHW), 32))
                let icWBase := add(weightPtr, mul(ic, icWStride))

                for { let ih := 0 } lt(ih, inH) { ih := add(ih, 1) } {
                    let ih2 := mul(ih, 2)

                    for { let iw := 0 } lt(iw, inW) { iw := add(iw, 1) } {
                        let x := mload(add(icInputBase, mul(add(mul(ih, inW), iw), 32)))
                        if iszero(x) { continue }

                        let iw2 := mul(iw, 2)

                        for { let kh := 0 } lt(kh, 4) { kh := add(kh, 1) } {
                            let ohRaw := add(ih2, kh)
                            if or(iszero(ohRaw), gt(ohRaw, outH)) { continue }
                            let oh := sub(ohRaw, 1)
                            let ohOutW := mul(oh, outW)

                            for { let kw := 0 } lt(kw, 4) { kw := add(kw, 1) } {
                                let owRaw := add(iw2, kw)
                                if or(iszero(owRaw), gt(owRaw, outW)) { continue }
                                let ow := sub(owRaw, 1)
                                let kIdx := add(mul(kh, 4), kw)

                                let wPtr := add(icWBase, kIdx)
                                let wEnd := add(wPtr, mul(outCh, 16))
                                let oBase := add(outputPtr, mul(add(ohOutW, ow), 32))

                                for { } lt(wPtr, wEnd) { } {
                                    let wWord := mload(wPtr)
                                    let w0 := signextend(0, byte(0, wWord))
                                    let w1 := signextend(0, byte(16, wWord))

                                    mstore(oBase, add(mload(oBase), mul(w0, x)))
                                    let oBase1 := add(oBase, outHW32)
                                    mstore(oBase1, add(mload(oBase1), mul(w1, x)))

                                    wPtr := add(wPtr, 32)
                                    oBase := add(oBase1, outHW32)
                                }
                            }
                        }
                    }
                }
            }

            for { let oc := 0 } lt(oc, outCh) { oc := add(oc, 1) } {
                let biasVal := mul(signextend(0, byte(oc, biasWord)), 128)
                let p := add(outputPtr, mul(mul(oc, outHW), 32))
                let pEnd := add(p, mul(outHW, 32))
                for { } lt(p, pEnd) { p := add(p, 32) } {
                    let val := add(mload(p), biasVal)
                    if slt(val, 0) { val := 0 }
                    mstore(p, val)
                }
            }
        }
    }

    function conv1x1Fused(
        int256[] memory input,
        int256[] memory output,
        bytes memory weight,
        uint256 biasWord,
        uint256 inCh,
        uint256 outCh,
        uint256 H,
        uint256 W
    ) internal pure {
        uint256 hw = H * W;

        assembly {
            let inputPtr := add(input, 32)
            let outputPtr := add(output, 32)
            let weightPtr := add(weight, 32)
            let hw32 := mul(hw, 32)

            for { let oc := 0 } lt(oc, outCh) { oc := add(oc, 1) } {
                let bVal := mul(signextend(0, byte(oc, biasWord)), 128)
                let wWord := mload(add(weightPtr, mul(oc, inCh)))
                let oAddr := add(outputPtr, mul(mul(oc, hw), 32))

                for { let pos := 0 } lt(pos, hw) { pos := add(pos, 1) } {
                    let acc := 0
                    let iPtr := add(inputPtr, mul(pos, 32))
                    for { let ic := 0 } lt(ic, inCh) { ic := add(ic, 1) } {
                        acc := add(acc, mul(
                            signextend(0, byte(ic, wWord)),
                            mload(iPtr)
                        ))
                        iPtr := add(iPtr, hw32)
                    }
                    mstore(oAddr, add(acc, bVal))
                    oAddr := add(oAddr, 32)
                }
            }
        }
    }
}

//  ■ ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
//  Trained Weights
//  ■ ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

library WeightData {

    uint256 internal constant BIAS_CONV_BLOCKS_0_BIAS = 0x10000ff000000000000000000000000000000000000000000000000;
    uint256 internal constant BIAS_CONV_BLOCKS_2_BIAS = 0x0;
    uint256 internal constant BIAS_CONV_BLOCKS_4_BIAS = 0x10000000100000000000000000000000000000000000000000000000000;
    uint256 internal constant BIAS_OUTPUT_0_BIAS = 0x0;

    function _huffTable() private pure returns (bytes memory) {
        return hex"05000006000006000c21000607005a1100270800d61400380901d416004c0a03d41500620b07d21d00770c0fde1300940d1fe21100a70e3fe61a00b800000103fdfeff020405060708090a0b0c0d0e0f1011ebecedeeeff0f1f2f3f4f5f6f7f8f9fafbfc12131415161718191ae3e4e5e6e7e8e9ea1b1c1d1e1f2021222325d7d9dadbdddedfe0e1e224262728292a2b2c2e2fcccdcecfd1d2d3d4d5d6d8dc2d303132333436373abdbec1c3c5c6c7c8c9cacbd03538393b3d3e3f40414243454647484aadb0b2b5b8b9babbbcbfc0c2c444494c4d4f51525455585b5e5f81a6aeb1b6b73c4b50595a60657f8f959899a1a2a4aab44e535661626367696a6f7076787c868b8e92949fa0a5a8a9acb3";
    }

    function get_FC_0_WEIGHT() internal pure returns (bytes memory) {
        return _huffDecode(hex"a6cb29b12e13518f463b2bb7a07d2109898a61e701fdb883592f32395784932809aee921970faaa7e738de57c49c44a8bb93339e23f2c8094765b85437305d3eb3d38a2ce5dcab576b6d5ad588c320af4828acc8cb26985fd892850e7293b6699b591a6c1867bd1ce094743450479486545421149596e28d5926b5ad438ef529bcbafd1368efc3fae915a3a8466d8a35e8d9592b36e2d7a87abe930a1f5fa28a8ba265237e3d9ed330598aa773398d9cf544ad8828fdb709d13b160f2537934a532abdd19870bd540902088def285e74e9d909b9734e2e476b24ba3416db16886d11233dc0ab69445998ec7763a9954c0520a5392d29d0ff3b66c9553994c2a93a6c99ba6a207ee251b9e94234d98032448d64b52369075679e057693c89a67bd408f0da9dd6ca3240a5cd7d5737bfe2edccff0cfd995d4a6ee7f1fafc3dce2ca7ad12b3fcd51edbf59e157cc299cfa2bbf04b6f8a7c1bfa18762414b5571277a4ccfe24593d0465cba9529d55d7e3948785c529550d88f256d2a1f57c0d787c167511fcc34efcdf5f812562e19624fb7f495b8da1ec19f425b676cfccb7d24cc24338ab7f099f2e4e53d26a7a31dda310fe7fb09dbedb964b70603229637c4bd5cac5994db13a6d8ad43d4a68dc646a82532f58ac34e4318ba720224c31613c65ab3a19240f67510e18c6956a4cf1874f61670200bcb5068cdc66412976eb5b9babea761242fe5d1258790cb049ae11092b901d6b980f8c81434caf5861c69844f4533be024c7b551283ddd44906abe795f6157c77364e94c027259328811c9a9b0f3a22818d83fa177ee1e92af5d4fc3d35593ec0a88d704824e3d26e65792d35ba4ff1e1df640be70e65d76e2765e62aeb9e268bcd263960b5b29170b9a7601838b1bc9cd27721eee7d8c51a356673c7d9185724b45a99979c6e6c36ab456bc9bf1d6286f04063c3bdd01b8211da5381e3b453447630556bcb39cb529a042bb0a2946810c95bf2f46d3b44d762867e057f829e6f66f096a54a7166b1cd11124a29eaab76d2d72ba223fb9a9e1a6bd0eec18bb641ef749f5ea4e4d6b8ed11f12e4b07bd329b16b0f41f2fa51045c7a75bcfb621dacfca73fa7dffed23cb6dab41c29d61be74c77a62aef40fef8fb57444445ba2a20722c682d7965eaf39ae3289ccb7c6872e7470b175ea12a299d3e6f056fd3620b5912106d98476ccec7a033e164fb06aa853d09db70654addc1cca3c7a869af48a4b55777e98a5e84219d1127cce6337b7b97cd74b0b04520c7cdbbc6deb34b1b9c9a8d2c66291694800663b4b1efe135551bf954d14ab1bb6ce47da2e8a0a61aa9b7af588b6b926312ad6b1e87a2fd8136a7c08be076528ebb485eb93d830b89854360f30343cbaac81240dca6592c9cf006aad40c931fa3a8830e4d9927826a20eac3b3cd7ccce7c63837acdb0231c97aa40c6ef2de1cb23618c6cc4c7a155d49ce09c140a53da34c7930b495a9a08754004d58602d54d82a2b16100af459ea3e9b0325ccb11f32aa9bda43062827b6437cdfa5b8fa1ef52f7d4a0f970c57b487d3774f59ff534bfcfd875988c9de9b3adea4eef3ab369e0f5686efbdffe3bf8bd09b05631628f9f2c4f651476e8b536fdbe141c8cc8c9978ae4820df9700f7694f652bbc127c6cdb6650339dccfbe36473f481d36dc7675359273e0fbd8f337f9b8ab0d1b2619c2707faa7df0fedf27ef1e6aff2f18fd95f81de83f2edfa8c8bada14b0c6d242f3dae3c1d7e962eaae68d764f74eaed2149d8563b9b698d8323b4853cc0515cb0dbd351a8c07b87ae302561aa9a61a9ad156fc9594ea2ec6b86dec790aa2e5c0d57d424b77d4a697c17e057d728f09778938ba63a0a85bbc1b003c1959b206226524ebbd69491b94ea1192d2a020d10a138532a4802c25565843eb006c8435a9420a1ca56035d0ba99c9a86e74ecb0a301409cb5a641569152add389802d1239eedbec62351d9df6907e362c6721056d10cc9370646ac6c634cd9d7963396ab51fe85067a54987dea4faad9e26318fc5b2d17598b1c36aa58f4d57949d282bcb83a0e82c4d09d615ca463047e921ec6a0e0d499c89c546fe8828ba5288e9011ef73ed544427bd0b4615aa6797ac8c97de33741092776938f62d92b69ad7aeebc58988268f9d1ae6731957d595ab9b529d2cfe37ee9e741ae9c286661a75c58f3892ed33724ce7b8d1843619d04051cf308823961be26a998c108cbaba11e1afabe863f441e7d76bce91d726eeb781ce3a265537d7b956fdd792efb3b4aad04486ca65ad1863717ae0b403cc1a2694fa150f02b5a9bdce92b83b6ad30023e196906804b11e0b1415eb05d65fa2139a84909e6a15bc0aa5a873eaa0750247210a5250a5f161dd3a19e1bad8559a3a66f02267d0fd9ecddaa6e38b5bcf5d28edf6764e491e9557d50c8112c331104945791cb586ba5b416e78037ad1b422402448b1b8edb3ebda22fc572644e450d1a5a76b38803292266aa60e804692a28e3b1f66b3487180cebd8fd9823438d5a8a0e8b51293e40cf177e2b6169195b170d0b51d2b6d549a4f385720e6b55a0af49d7f70e48e8972353f850f6806a2c535160d930f7cd04d4d63286d495b71a3201fcb86d876daa6e8a56d3e647a297e275ad19d32333aca226dd9e85153424bb6d8749a4f4880c89428cfb58bcd4e88cfdfdb96ad47766bc9b51af72df5214dcdfe3a8b26c7122e95d7367d4e7d5f60d27ff4b3cc778939e3db34fdbf548d4fc3e7aeb1a3351f4c5e2c72bc7dcf4aedd1416922c8db2de3e0f4f8f071e6854b8fb41aa3b607a259ebcffd2fac78b74db94fb46fa289cee1b1acdfc41d933560dd7b71f9355830db8adf2be6d75d11d994599fcae0c7d27a4ec46b270adc0238e804331418a144f30da5ee9ae309574252159bc6da4854a86822c01d2688d7c1a84cd4d4512114479088b479690dcd502f1e0497bae2582d4d6e9f43a85dbd832cb5a9368124cf69bd0b9d1a16e6682ea05aaed912324b22938ddbcc2fd33ce5d0e32bec75adf8158f4ed7625d8dfb870e050556bd7d6587e2f1add10a50320dc38c0d3797165c8187ba1442098664bb1bb213d520202552897254cda3f00649b879aad79c1092c782bbd70b87cc4406b1e046d80edfc35f3a1f44b28d1daf2675cdeaee7e8eab2908c206e042896c3a8346ba6a8868a14cc41d34e49619061d1793b58d42952cf794d6863a3e3926b5d516c59a6cc2beb5cb75ae402c7d8d6d356af8647a8c74dab6adae5285bec6b74b4c08f2d88bf827b27a9c375f2c3d6d2cf42965cf068ccb03adf475f7e5465a10d22578589d766edacc93e7b8bc789d4b56b1361cda3cfb0d7e9e7423d6e9b00e7249c51ee613c1d5c2053d8b22dc3ed9f023ac7cff0205e9a8ced5deb272ecb5e6e1afdfafb77398fd3d6dd4c5f6deb2a474d9341518a6eb156a83940bfb0f5b70f8ed60bd0a9d89a8010c710efd80acc54837a2e880836c34e49a121a6b3aeab7d1ce4e957cfa2ff9fd5fa7b737693f87e46edb1bbfb5c6f51dd416bfb3f5171a112a9731dce13d3ecfa03bd274d67adbe4e4f4c98f35a178fea08e3426018137333d6b6be9d7c92c1d49b5ceba36906bc8ab311e6cf352c5b6447292658889dad81469b8e00f40272c278151cb4c8a03c72570a98a532456a040dc9ba37c4d9f5d6095cbe84c75f7a31486df5b24f13b92469843124ee73f7e90fafb5552eeca2ac2ddebdc56b04aa4745c26f46ce5778c0d51a5cede5db4d7a8066df4e29b87339dcdadba816f9dcd16f121d7e6f2ab9a2d68ce375ad1f2e1b8b091af1f47899fe6d60011b249cd47b3cc4ee3fce12760568aa2f750f4a96391d3dad009cd327994a75e82b0742900d13588cec286142f87a7a9116e1fb9a2aea60d8765f18b9ae4f106b87792fa7d4d55437b7182498219686844bb34ec4f426c7621459939d9cd76acbd0db01fa834e2c52fb5af6a56c96e4e1053929c443f112d4770e41d58006bbc60d435be643865adac2954c4e0d54395082709fb082c889e73d9a6a2852aaa2d72204879d741a35136551744ba6e4ec858585c26ec9a79e6e2307a425daaf7334f154b5bbcb8eeaa7d79cac6d2f6596a13754c53e69083416388534f49408e408d039100c03493b0f3ec3231520434514cf450b10f927a1215828c15c2322a6474316190672d4d1db094cfa3a528d826c3faa989a7297cac534a95d89bf6a07aa9884521468f0d32ca69a4a233c0a5334baad507bc9928aa046c68af8434689d8344b061add32c8e55f9344f0e3a4b4fcbe6f5851d6cefde1fa2f0e1d794111f252ee33e751a9e3aba31ccdacb62bf9aca670ad5313c71be4c705fb7aeccc74e48a7a2b96936c0a8d69a441a88988caa4a500c668de2b2b614f45935dbebea48d9854ece8390874239279c5b8bff379bb1cdff9211c7fcff174c1f52be8f37313349a45fb397fffebeb717a7e1fdf86f1a1851a1844855639a128ad0a0698a4f0d362b24d43f21e5a4701f53a915341039d9e1463b1e42c489689846c82b73d947fb7425febd5fb18f3ea759d12f97f5f5208adecaaa57ec7fd7d9f61a80652f7eef77fc387a0efd7e3f626b5dbe8c9e7f9af700336cfedb39316227b6c968a12ab7d86485ace40c8a6bd09892081f4247ef1c548c3921867494aeca2aa473ab3fa4c2ca61e78c663092453ef618cdcdb2f4f6fbe6bae999426c3f1747d74134e9e75fa31a71b9837057fa3b6b752e71d549686ae1b48e384d9fad6eab5c7a9fd3a876468c565aa0db0433103aaa214a6634968b223e6a3516f4ba826eb9a75845aab196119d1458015c3e665d150926c494cd84cd2c4760ac03cd80d09d3bb6309d0a806a4c9a66854a6dfd1b1aade6e7c7d4b554e1da924beb1c06d8eb26f74d9bbb4b59016cc1264554b6213b9639005925f4df451514aad069abbf00a831634d2b72d14afb826ea6e31204bc8a520478585714e7e326ca9af5e9aea25a0c093a65ea07280fa6459c76306bcd8fab8fc0a41ec03a76717bd0ff19ff2f36f2bbfbe4fadfc7f87f721fe7fc3d853adb95e5bf95143c1b64a8355d26be5ea0b1c161711bbcf16e5dda16b273ec75968a469918a06669355a8bd076c06fc6bcf6dbd9b573abd13e4d4e7a8ffc2e47b54f6bc60422cc151ab5d95c2af512aca4ba45bc65ea87f7fe929f6bc7775ffb5bd3c5f63ff3c7ebfbbf63fbb5fd08f141ebfeca853167d59a735c4d930a73eef40f0c4c16b88c02561f7559187908b5a84d2c693000dec3cfce5c0a2b98dd571fceb993f5bf320a79f17ba9ecbeeeaf4f87677fddd5e5f83fa9bfebf97e905ac3ede3f6beaf8c1410a05a31886aa2850b01e46c6075cf65632a7298c548184a1d1193d27d6038b540a57406cb279075193c93d8baa2918814a0c50fb0869a4ae63103699a640439688da6eab17248709baeab0e656cb51b5c553004971c323eb9400bc79b29d39a6d841226d065891a0000d9a8a88096530330e2313360b2a4a64971123d3232a9cc562238075339b310453b3660065ae58cd8ac05c8cb6bbd5bac1d84a7720f9054a1b8900443006ac5211f08ab38d60c4c234cd30c206a14a0364be745a83e9e78aeb056a2dca98793208354690f92c45742a48cae094c2bd21d3982a0dd71d416910a079d40ebaaa40c48f1c2401b54d4d4a1ef81a40e36109d5082046b0ee5a32cae0ae487c3de431847b8f852e860d108acad4a77444b738eb2c88effe36363a33fbd4cb6f8d3f76c3c0d56f1be2107fa3c4871215e3084fa1068f3acb10ceaa8229c6c9d27db21c04b71f9d90ac0a82c1c6068ce24916e336498066042a1de3657c8127f0406f46df9e2bf06bfa8cffef67ef5e68f8c3b83d1e66ff6e6ec45a7b6aa5569221c974fa28fd82053a98f2a2f06b41a4b9868fd52c6f88d15752440ce9ea5133cd34b184672538a08eb42e587a818903a0ad234f16b98034b4cc2ac91941327132a695002dea123f422908e7c92153a961a1398a00f40ea0f124867a0c52539b1b6bcb055c32511a9b9696f36bcc2513c7ca9fb2ab9488d34b62d1aea042aa91a5391738e29e2a80205c20ef191517f5f13aae0eaee468ca477cacfb77e856f1d53742ca36676acbda82b857371e750a806f567c71890d2928c8c9c863524a77b0b777adde8f9dfa60de98975edfb5b871dcb40054bfe27fdceb33a56b4cece2d77258e47dc96eb87e460792a42c0208669ec435b5ed992a9bdaa7c5b174a8636f7868129e74cd354d475b77a69d07dfff7cec4ff2ff15d33817b2fe7353d9f5bf11435ddf37915f2fe7cc97b8b63429d87a2e688c7c6ef9c6d71b3e85f8e33d982b25c83baff445ae0d7f0e5d8e008fc5941d6d1af47e99340db57541dfcfd3eacdcfebf51d24b6aab349f2d09dd90c44f8210a73e5e54a919700fb23c4f3739b62af42acd72d5aea990c268b98c6ac9ce7badd99d8c34d08505752e162f463f492ba3965e93c83b5195bcec2dd89d49cb6e81d8aa260a840153ee95f056090038e134d5515e26cf5061bd4522ae6a1e1c05d32bc4208ddcd472159a5b66a7c85a0f718256d5876d00e39f19c646185c05559f7a0377c7716392c9208aef2ed4339ef877b05764936b11aab96ac303740fa4db522bd57468eb2b39f73733da8a7729944629375e65682c15585868572994df45746f62e37e714b4c647e616b0f0d57826c769b689a11a98bf79c3efcd4bb63e79c6f359a943c465ad897b99d68de907ca9a3ecf4b79a3b2cdd98c721f11ed283af6dd928a2f7c4c6386f384ec1777554c68b5e27d1161be9f1ec6c112ec307608d5c67648dfd23ee1260c7ce201466cf41f89c221d590f41376b0f930980930c407b3e3aad104c58627222d0595d532f45d97367c9de11fff04febe8c5ff77c3fe8effe427c17ff6a7f96acbd1912ff2d88bc946b4e068f345aac92ca2434764996c094d992c5aa7a026583b56575ce72780c553cf104468213db4695695eab934040276928e241661164a1b142e751346a056bad594c18ae2321803163ec4a430d111650534b51250c111488a014c158a00504094d9eb824ab907500a89284a766622045c8927a3a778ce47a9b93d13deb7e8a39a5bdcd13731954880e5d8a67100282913f40ab5d4309a733eb194a822a949958a934e1d70ca0d29d30250ab486830e14c284a03b4c29de3ac11b518b613eca8e3b548b2eacf99e62646f5768ca8bb7717b94ca0a9058a87d9ea6c618fc4f5e21ddc5745a37412e92e1df459e69d694951d01ac46acc0d29c959a22d60b48a86a0fcd727866fc7b9f2f241431079d7df95bf50ef8f4deb36fd6c7f83eefb9fadafa7eb27c1b9534c42715e43946e82fd0050ee62543c135671c7b8da088ab0a364c43f92a95aa6fadcadaa81f81604d15749f91a8f13f91705722f9e7284d5507831680bb59140190497fea298911ca48f8e487e092132e3a16d380591849693cb22990d86ff5cfc5acd05e3cc4530ce39d89451e56733e8036a091f4b7895ec5d1513d93aa3a2aa42692309af4f36252c9c6336c94472e7c3b12dea75a28020bbb0d79a9c475e2431ebac0e488291d2d26bd39c69ec1ce203956b95a82e52d92d48d6691641a753aa9110f60c34b5bc51507a461ba5499388f65022b24f04516a215acd3604e8317d15c63ba4a0ae578b3d51457a1708e1f0adb108ac36a885a898d3cd5768e312dfe68183130367deae7582c67bd956861395d5190a23301e78a32bc78e1d03c295d42931acc2f22e609a4873aed935bc091f6972c16dbc1cd4843703458c97658c54a3707e3435d343ed50fc2e9f799c10b54c3aacc47b4e7976e2f4733f55d0df9ad21945a385cdfbead3e6c3b66bdb604f299c7652dc3d27183b1bfe85f0f422725cda8fd7867f26bb078aa5948575b1ba0bb767bf2a1a1af4c4f1c9b335d482ef71856bad1e29a3ed2571ac31c126a00b33b7f6035d6abe8a03abcf41bdfcb6e473efe73b3ee2dd7e9dcb885ef76dc333b8fe33dee9ca4058ff05059ae3e1c1a7dcdedc06c9df36ce8ee80defa71d967ef77adfd4bdcae6a368639a361dd8ea6bc8b8ac7eabf4a5f444fb65c03d8da4e87abb55880e211a17198c904e30294a348e9ad7d9a12dc1d1c5294a8410c152bad85514d44b396c52525135cc0725bca4e59249afe53911a35a35c13eacef1087399a17af269dcd7bdc8f4bb24360801aad6eee8953a650949f801acea47757d28aaacd3381d4851210a2b4b6a2ccda014e24f9f3cd398bd3703d3a618119afa79de837d49d4626e4b4fcabd54d2607a9f69c3ee4d54ad096ea8a29237515a510f273be596f92a9923ed1d43433b3dcab6a2da8b593943693b7577cc301550c8c861b70b418dab74c0463e5befba3ce25fa5cb9d8f651b08acfb56f3b68b49c1ac00740aa4cb514420d315a7738554f01ab5421b06afd0af1d1cbad2801cef4f2547bd9d4e4acdd38ae515b3928df5b0e26303e98d6f8b6a5fe4dc743e742edf73c63e7629c0c40fdccc6dbd024d14840668775e3a2ff653e7e835abcb73282310ea9a8514ede7d6e0aae053ddf9bfb69e0edddf564b6af91f1ec86dff8adcd77f7bd6471693625265e4606537604cde382682528565d939118b8d895a244b5509332a835d650c5da2c67485ab31d017498d793af5ddde8c8dc737095436282148e2ba146ba4f832a112dd4020d2bd88107b63999eaf0e2d5c11410b0c7047f6caab464cae6f1825ef88874c29cd8694cf311016a20c7612c965a8a500c0886a5a120826a5a0c92ead4bd681a4729489a32a49d0a1b0eb9ac16549eb56cf57182b9cc28f294a718c2275612d2a448c7d8e50bbb4d8b16969d03f4d91c1909d5576929e7b7e9e34a7a160c7b75eb9ca5069aa62bc1c516901b85d2cf5287c62c932d1d34011d57df73c55c87a0c3b5e389ed07326351687d6bdda39a34612e05173e504a1088cbf302852505bbc65c718614cb46c9ad78714a1eaa0a6a33a46f332ea51147618b8b974b3b773ceb7b2f3ab47734f9786435bab0487baa72d9e094e4f8850e58b054b5d770daba8b9f23cda7d59d18e4f87a9abcb9e943720d76a29372fa7891aa2b9d167e4fccaa7d1bbf55c6a641a2f228137c41cf40f5752cffa727adfa6dc7bc3866cded70ec77b465536d4a95fc1fc2c63a0f6bc1f32a", 8192, 52192);
    }

    function get_FC_0_BIAS() internal pure returns (bytes memory) {
        return _huffDecode(hex"9e06b7bd3dc564830f766ba31f3cf9a2df26c516d3eab91a28acde13d0c06aafd54f65e4b06b8f5fb28a2aa1e5c9899fe70fb92dbe4eabf1296e6fa724440bdf65ab55d174dacd97776d5d683b352cf5fda5497b70582a22276bd6a6a8ac975feb7d18fad2f499f79b019839995b26aca9464318ea6c27766b9a691c2e74726773d1fc1fca1cd1af8e17008b6e6d3d6e9eae745e330ef5d6713fd3054a7dfeace1ba8253a5024dbab63a1afe8ae581488c1bb89e2484afd4ff44ed93aed6c0907d0f5ccaa8db42a1d128da641b9e5042d8bd796e3c3440", 256, 1720);
    }

    function get_CONV_BLOCKS_0_WEIGHT() internal pure returns (bytes memory) {
        return _huffDecode(hex"0a61217df75d9475aad1b466a114aab262a2a2bec5763e2a30f66f99444c22848536b3856793bc9abfeccb93b4ad9ff0891b33fba70b8e69b2eecf17a0c6a04130366258dd207c913547034e303c89f8ab751716597564b2b1c1d5fb7ac3c27eccf1a3b9b57b75c65cb5ea0fb6c6b2644ce01afb16236851f9b2f53292e76754da248677ae6987c7969839bbd8ba48408e7bdb16d3cc6930a4a0099fa2752c34495f528a46ea36b5b0cc0a0fc4c6b272af2dc3d344f9e2064b0fb162e51e509c372f9403abeafafd28de8641ab6336aaba38964643bb231abd4c3b7c9ab1a0e242372216ce9e784e20917f34111a936654f1900315b9d7f7c369936de477680885cba39f839f8f2c5411c4949631ea05d5351ae71e81705b473cfce780a62121e7296e620dc334ccb444ddb751f3fb65c58ae8a732a9455b5309cfacb873f552e0fdcb22941775cf26e6241bda355e84f8134d246d6bd59377d9766492308bed1895ab5708331a4caf983a44c9d24e3560ada0827aeaef9959d65ea97328c2860767867a8ac1a6d11b6ad31281a29a0dd6d465b9a874aa798f3b11c5ff1fdb5efff2ef00cdc464969911e9d2dd563e5b2c58cb2caed47e9e24f24ce1a38b2a093a4c0f7a039e129868f4edeb4b4e6cfa69834bd5d18f80c2b9fb04e58747b23a9cdf37d34cf992e2972186d55a2b4a2d954cd1ad3f4396ab8661acab93437a87dbb866938be89fa34335fc42e1977024a6a3ea66211d660a8eecb9025eeead0631cca834d255e13169503d9843e4ed6aaceea5ee704352a920706cb855a5b113ec0583849cd551d327a4412526222d26e62d853a7520b1d8071938389547e648facec39a7df6bb79ca75ce0f0aeaa2d0a7a9f0e2aacad43ada61b16a296a01739bf1e7d348610a19dfe72e437229cfa23f9aa78cfcfcb5433b7191af2093a64292a0f4604b89146d6a7410fa346a5be136505bae9a147dbefcb64a7dadc8625003dd06c8b999bea9fb86339b5be2589e931eb968f27a2a3e6fa03aca1f3d0da4d69cda7d5f943d2759dcbb019acc86adabfd2adc974577298eddf94ece6f85061578ca529556342e0a72cd6476559aad534b54a3da1e89ab720aa4af1c91a4aa10b9ac184f0a89dbf4c3358609fb931392a7b8f9a0b4b566fa9812978258d6ab5094a48bc30ca3d2f6cc7336554239e96dbcf61881884f51d881a85755ce6352ecaacfadd6d92912aa5bab6a8c5c7e57f9533bc2a3659bf4061a99935542e79eefc35aa282568d42e6be25427b099bf5d45906b6b3fafb9ac95eaa7b1a2ae5659ba8fa9f7f4d085df650784bb0fa723dd919c7fc9a7381765f1dc1cc6e93664271c6434af682dbd7f43182278ced2059462c0fc3946e9197e46f6ca85714b32c6ce489ad243ec046eb75b01152f6d15e46c6e26c5156ba194deb331fa2d21e3be5575f95c963b340f2e3a17f0ae04b7a94cd8d14376c98f8da8ef5c95cbcb9e440c3203e6172f990e9f6fa7cd85b07eaf3939dfab8c2b1c6c67a8da2e72e9d881a8b4cfe73c12489193ef48be3d5d281f2d35d436adf091d439237e9ad00f91139a86fad4b946290963c1d1630ad4d2f11f2a773cb1a76a3cd49ff9b6de5fe643cefec4b986c0d1aa50d48988ae19b502c24f5f587595f266d34029ab7311b190f8d922a53683808276eaeb49ad6335a98192e72e66229dd3973b38dd66d42b37d1cb813e3a0e3310fa34bea0b74abf899d99b97c9f33cde730e37210b70c3195193a3a60ad3699a1e018f3a38cfd5c59d9a25675440fe4f4d2ffd3dfa299598bd538766fde49e32d9c0f5cc94e1e0c929b759cf5aff0f86462411959d3e7b512f8ed20cf91961eee73adad9847c5e9d8f9359ba9b8dedd91330362874fcd7f5427d746d0d4b778a978ccb467bdc5e157154fadcc19bb7debd57a89d22c276cec3e6695338b225656ee496dce7988edb121b18a730a3b0155146d5e3c6ad671e9a8614e2e99d3257679758f01875fbd49971507562ade2cfa3c573d29199157c8f3a69bd317cd47333555992874e1525c23b50fa6b8d5616772ad4588b68b939d6a001db26f9c8dd9a3433c392b5e05c4acce9a5d94d1f24af3d2796bf0d55769ef8e287feffe14fafa5a3dbb33a43e8cb9a5839505724d3beed0e8974ea6eb83d16ead167930dc428818b33f54c25094d7919790e9e7b28f264f05e1f88fe3373c1cace271937c3e1cbd35e857c0a217377034c7c40fa546c28cd144f2c0cea928aa095b581b0b10738c2d1c9d521367319388278752a22475d2d5dbc1d36ec809cff39b67e50457a6d8cbd6cc425823b5bc7a0cd7b3375efb386a526365ccb149910929e43329e442818adcea26ca922344b18a44f719819d7d341a16745ad4a9b4c5948bf5b9ede897a6d320fd749df96f7926f8f7f4a4b858338059a8838f6525a22259c6823e6312359fde9876feea88e9ea57db1ae4b213374ef5b7f7a74add596402400fabc66b9fe97d7d3f7fe5ad788196ac804b9b621cf30f0c1a2c5ac0e0b86dfdeeaab102fd33512d94e695d2d32234e0449423354ee02b24928a82662025623a9034fb02d2968d68c30a723036c7af60bb3ba9f4a2f79d7bae9f67fadea5654c3b422b509a1bd1c2e5d6abc0b254e69415fbb63d0592ddc55514ca923182bf6a117f93eec9727f7a7d83972f83f751fec97ff5fef4156ade19193a1e33efe94bfa7e98e77e8e74c3a439d958d6bbbed5d374709b5549232d97f76e7d69f5bf57cc5c65f24fc9cac73fc8e19bd4b0bafc59932e674d73cec6f7f517c7fddc48ceb540a7c3ae6c525eb3cfefbd6f48b996f65fae305dfef3962a335f5e49281c7ad7e670e2c74d8a405aac6ec4d5ede0c8418c5506c1cd8c2f99ca9bd379a774f02e24316adaf7f1ffede57a52472944ef5ef1ab3a97d9441075a85cdb616ac50b38ae952734a7471bdb106e84ed172294fb9d15bdebc127d5431a9557d70a957b0e5e2b75d48cd4d55791a4e8e2dbe9b9ae38bf5626e2e4de47c5b7bcb0ba7f3c7c0698633af9921345564b4ea7ec5bd669aeb74db33d758f354dcb9ce835d0cdca5f3aebe22e085a8ffb49d43a8fa0d3fdf4e747bd7bb84b68260b5d9f5b183d6fb610248a54d77b0aedd1851a8ed2faa2ac12597a95ae53687752b4ecd4514c2ba4a9f3d7140dbe83f426d3974edb8d13e76cd0b28abb18ab57bbfd30cdf875b9393ee6f626c8ae6e1e35a17f34f67002e275aaa126427f269370dc9f833baaa734326c08c8f70fb913078c77ef59a60850c169ed3d5ea69e6622dce14d8de1036e9a4f14f23df22013da5a2d37917444958c88f8232b303c88aa34ad8b624427260dbb60abbcfe4e9e4727e2406e41bc653710d34d874f41bb1b83be796b55be0afe8af35d9bc9f3cf1f97c79a9c7c1ca8408cec85ea50ba499ab7c936ab1b2859a8091db2196dcf5cad8ec25f0b88e1b56e61485ad43080d8a9d3ec2b713723e7232622e087e5fd1fc87299fadd0edfdccaa6915062bf6a676141ac3883762be6a0ad3e87e6dc56e5f9227d7b36d2b2641f9e7eeea823b568d2b3918e77fcfe28ace16d31b5f2c0758f5afa12432fee6dfe38588af454479b7e4e157f020f632374b62f1147f4588270d25a1788e7115cb46f9bd0e64cb5140a663c4a8d54c06a3cd93c5399c9150ca03c1ff3a4cc7f734d1b5c3869e191b1c0486ced751dd1e57ba6cdd917b9f0f55817775a6d1f5f2a4b4e5a07eb50b1b5df9455274d603ab376bef2c81012989b044cdb94bcca28d067190731bb27f84de94dbd11ba4f572c5cb7ea3e28824bc3be187879111e43a050f6a7a911356ae1bd32ea49041eb0b4af13165e26cb868e0e9e4ce81245349d441551e1af0eacceea3509b3d667933c7a9e82cf54ea3626c037f8114d89485e310d2a00a862e6bcc52fb08b79af6b2c75d47425324622d36462b9f9e8535626f6d26e2c800d56fa0ce79dfbbe0fd3de929efbb3f1d9c7a61545399ebdc40df3735a992db0378ced0a2e2b4042a28a444dc0c60277eb3d3bdc544da0a1354ebb9562ad14a260fb3c4279379113d32c59695add3393c4f72ec0737f87b7d7f9f906b060fa13cef7cea8383f7416bc7c9d81b6b027d80f5e25f6e59398628866d7a9461026fab3ce68a59d36ef7bf89e6fae6f2e2f561ff6de43b285e083aec2d8b772c77e8e580ca7bc34b3192fcd0d8dafaccbe19cc291d67237c1aef514da94d81834cbcb72da42ab8196e38ce0cbbaeede7356d87e8230b96d4180f3a9cfd2a69ad9a25e92dc65861c8f6373aa80c207a375d6e8566f8241dfecb7ac973d126d169660db3a7e59240d8ccb32534a1b8d223aa9bb635d4acc81171841d4865226952c41316a053b30f143696d503fc78eb3c1746b7eae542e5f0cea5ba574760c8f72c2b15c6591d726d4d2724bab86e8e5ab8e091fea25969c43af03da4e1dd5c46316c6af45d62f0cdd889b4ada5230edca14593c9341d9fec41130ff1d271e0437919f3a6c19152ae9d9f70a434bec903f5f625e9c5233d76100dcfe146baba88d406105bcdb51fd0edcbd4fc3bc5b7abd61e29a4000920c3c443e09694e721506cefe1de9337b98a68d57ea0911a12ee067aeb4a53ccb841d15a931fb03464306ea7629a5ad469241d932eb564258e5d120fd3dd0a5d0aee6ed04b80", 4096, 26552);
    }

    function get_CONV_BLOCKS_2_WEIGHT() internal pure returns (bytes memory) {
        return _huffDecode(hex"a8c7c559622f7aa80b40c7536be538780a669c1955ad840cf41609347c79c6a7c7e51e6a6496b3a6646816cc0ee6e6ab99c930dd694af571f2e4fc7eefa558a8a6be5a7e41cff8ba0dd5e49ce82726f1994bb16e0f19d5b721cf2289954249c3d3d35badc69d91dc88268ccbf59b94c012158d40b0af60e8a0af42e9a398c546e68711bff372231fa3be773fa6c492c88debf8b41c03b978544f55c46d0f5fcb856fadece09a70ed654aff761d757b1d1dc76fbee4e8f8a3f45cddb8d049e8f5ed05be55bfc44588940143a08d34d5a9ea334980a993930a453923d0643491ea8c20212035249a0b01d4c90701ab43e6d8e819372854c47cd0bf97f568cca7ed73b977e06e5b1ee185a77d16f7622ddf6c55d3db1657b72450ed9d3b29fd4326e47635a1d8a03a8ef8bd2772237481222aa69d8c8302a6d514bcd4184326b2bc914149432d3108a530b6e78963ab311b284b07a5cb7f6be15d6f717c6adfec113c82c95b5af681f2df8a7ac73f07c1bfd7197f1b9cf7a588a8e03092f25f0ddaf2b6b5fe1951712d6fcfa5107f67372dde78df35b994bfc8421ce68082e406a45133a988cd5d648d8b085445744de907212aac60caa4cb24608db60a2ae6067ab201ed559258ff6e6f03f657c0dc3a7caee6f0e3241e0e11a70f266f1f95d7f4791be4d3e7747f1ff7713def79750f9b1bc368f711d7d909aa5d61434bb02608685c0aa62afdc9a9e5af1f21840a4321de669762b51230059427ce653189f111234a42c0a5034b29d0ffbb234e57c71723481f7ef8ba9fe9ffc7b0379049145948f56e6b1b9bc0a3dcdfa7d0775ed1ecfd7fb288d5fcb1f14df8c5957d94260a8eefc6654a3b5487cc618e42398710e6ae0258a593206874d898cc2a05b0e44d7c55982a6423741f4227ab7b2cb56e2ef6653675799b8b1b9adb385f69333cae70480475a02537fb844d3e916bd5e6592e79707d509cdff9ffeaae78357a136b814e1048a1dd7b7eefc3fe4ed749fdc1c470e22487c8750d72b8706814843e9aa91193d5a93b0a9a5460ae62a66533b2626558e024a6eb0f31ea7b5c8efa9fe5a644bae28d564433e9b2ae7971c3e00907c718253363ccebb665e3eaa14572fb3249a8ce67c70794f7417123c81653fbc1597c079db5130710b2a386cb03bed1942e389f24013693f38e149020c074f3ce10446a209ad535a200b5d860cb7fc63c0f7b7d02a778f800a697dbf82018b25a3478d5724f7b3dd175f6b9a1c49c482885c16b1cab7afccdc70fe6afe29a3ae44224274f8f0f312b494991ad7630526ae7a381634ead3d16ec38017d31e49b484112263c1e7a66d60a956cd0a0d6998c7d231e4ff6ede417ee638a8bbf8acb11ece57e05a953c7fff1994d296de0b97e5d364593a1338eb9b0432d5b023aff73b4cfd5ea25d1d949ed47b2ca0374d4942a415ed191d32c53a4552ed1d5ae9844605539a41888f74cd4b1aa48ae833853218a4f24810d562f36877c1203a7dd8f4470e21be65a206d41cfc2263e4efcde886fd007be3e4d19fcd93f718a65efb429ebf035c4d2588988baea1d5cff9f5206afbe65fc3b0ee4eeeccf3b3b458e5a689a7892a732966a497e99b190200104ff2c945410ab1b06b28ce7671a865422a115e1b356dfd6e56c3ea689e531665ce48bb19791c7f879eaf3572d7aece79eaa27972b3f6fed256c8cd2e71a97bcd2c14296e5daa34747e781e27cc693a7ff8d7d3a9e92851f12479b5a21a55396188307a4f946a0911f494e900536a9e7d4692c85615240a260d628f01523f5740ca87e99c1e885f24e6c68e15e1da22030de4b9fd03d1b5d4eb6c9cacdcc67313b5c0a7703bb1fa7f270dcb7c2c27631399ff6f7a2127e9b916d7a1de0420028acafecd66059380412efa659ca95bc2634a3c92aca084084a0ae3a243e45c43b28aa3be16b428a79815afa81387ab976b5dbe937af76bef433e659a2b46f8c11676956768acd2d3145567232a7e15cbabd1d2fd53f0cdfb7a1432ad08e99374ae3e64eb975f1235a53267edee2f3495bf11573d00a48c806066584244bcf452b90e0a3196baaba9f25ad262fad2b4ca18f02abe94771e1c8df93270f1abbcc201ad30f171f2f377f5efc558377164a31f8bbc0eff9b9ffc3eab82fc9f524d2e6b72c370e0d4e7c96f7a346f35e356c48709181e022d1473039268973091cf569a2742a2988b95c762d24e6415c6b5319aa5af5bf04d6bf9ffe6307f83b7bc7620d3838cc1a12f7760d6bafe119d833b48c4fd82bbaea9710e6313e3b7dded7c9dfc07e866d5b90a8334e4f6f15577f88c496d7fb1963999c27df827afa197c16c33b12d9e9", 2048, 13352);
    }

    function get_CONV_BLOCKS_4_WEIGHT() internal pure returns (bytes memory) {
        return _huffDecode(hex"726c3af6e0246b65fbd92d068625be6ddc4c355f17528d9f813e633c16745d5a3fd3e57ff639f8815c0f797e0e3e7cf7ecedec75ef6d4935213498e1effe8e392607c18fc593c0ccc536e7eaf07cff4466a42d9ee33befe989ffd5cde3c7fddd3fe1c22d195ed0215ca1df6fbbe7ef197a6735c72c00970d2ab99f1c1d29b6a3beeb4267dfba263c8d3cbfe9538d4cdde938befeb7f1f623263cf855eaef787f27cffd990afa111d55335460702deae0c9c9cbc1f5fadf87b4082e3b922d0df94bab34b1bd2df333f43db30e1e5fa91fb99bd693da82e656b4e9978b9f8397ffde1c9a3de98d3ac9735ab3ddd7897c5d0b75fa09c91f57b31e0f6b695cfd3ee5f3bf3b0855fabd5ed4d93f75486fffe9ef044f44671737145b5dcd8b5afed752e19acb6dc7028a53979241fe4d0c7c5afeff25b4465e9a1fe74d035dc9cd21307340afbdf93003defdbffdadbf2fcbafee76d937d7fe7dd4fdafbbf5b4610b4dec2ddd43f5ef62fca3f73fe3feeafecff29fe89bd10fd277bdddeae3f9c39bd6f2fb2e2a5f46733b76ff7ff57719e3d7df40bb3d5fb973e9fb7e3bdcd9f8c5f8ff37d177f3f5fc5d3ff45e57cddaee68f97eaed7fe170cbe9f9d3fb80dafe8eeeca56b6bf2f02b93ed5e0a5ddb60ffb35ff89cdf86f7a977f5b3f7f27ad8bf07cff8a76fff9f2ab81ac1d1cf3c1d6d757b88d1e2368be1845ab77e8e9d8ea66e6f1d35fc4b531f3787f3e7fadef77ff240e434f06818307a96c37bdaeddf16f322945d157ade2f3bf9f9bc23e4fbafe566db0772f7f9ea3f0ab5d22574fd3cc2834fe4ccdc7f17bf8fd76e2afaf4a05dafb385969add22a346d70f0715eed47e6eccdea0bdb0eafdc3ce5768775a6e3cd17b5a3c7c06d6be177f0d1f63e38f9bb9478b144e03eef7789d7f810db6f36ffb73ebdb0c08fa69bbbdedf558b7cff3ecfedf925cf45577ec7f27f9bf8736ac57f421fd7fdc96b7dfc7eb0b4fcbaf73bd9bbccc9c3c3dec21f8bf2930c137d7fb6cdedd05527d2db3b067cd59ffc5d715fe5d0f1bd6b3c077b7c1de375ecf2537a2c6c3ff3f5f2bc97bcf74ffcb5a305c9fa31e67e6d8db3ab55b1f584ca77416b17e4c1f9f7b3a9b80f76bd1a3cc7f2fc325cf7bd3efb10f2f2ec8d393596f8138fae700cbbfa314acb9b2c672faffcdc107dcf6ffde7e1ee702337daedb09260df9bfa51c2c9b4e6d7d94936bb5caef6526bce27e67d0075d8abfe5913ccc71589e74327c1dfd32e2ddf5da66f9c79e9615d2d5287cc8857b5f0b68933dcae5490e5c9a3f4d74a445a108523512e430fd39a9c6e6c91a1d7598e15cfabab97c777fbe7f36dffa80", 1024, 7624);
    }

    function get_OUTPUT_0_WEIGHT() internal pure returns (bytes memory) {
        return _huffDecode(hex"f63ef7c5f7fe7febf83eb8000000000000000000000000000000", 32, 208);
    }

    function _huffDecode(
        bytes memory compressed,
        uint256 decompLen,
        uint256 totalBits
    ) private pure returns (bytes memory result) {
        bytes memory table = _huffTable();
        result = new bytes(decompLen);

        assembly {
            let compPtr := add(compressed, 32)
            let tablePtr := add(table, 32)
            let resultPtr := add(result, 32)
            let symTablePtr := add(tablePtr, 61)

            let bitPos := 0
            let outPos := 0

            for { } lt(outPos, decompLen) { outPos := add(outPos, 1) } {
                let byteIdx := shr(3, bitPos)
                let bitOff := and(bitPos, 7)

                let raw := shr(232, mload(add(compPtr, byteIdx)))
                let window := and(shr(sub(24, add(bitOff, 14)), raw), 16383)

                let tPtr := tablePtr
                let matched := 0
                for { } 1 { } {
                    let codeLen := byte(0, mload(tPtr))
                    if iszero(codeLen) { break }

                    let firstCode := or(shl(8, byte(1, mload(tPtr))), byte(2, mload(tPtr)))
                    let count := byte(3, mload(tPtr))
                    let symOff := or(shl(8, byte(4, mload(tPtr))), byte(5, mload(tPtr)))

                    let code := shr(sub(14, codeLen), window)

                    if and(iszero(lt(code, firstCode)), lt(code, add(firstCode, count))) {
                        let sym := byte(0, mload(add(symTablePtr, add(symOff, sub(code, firstCode)))))
                        mstore8(add(resultPtr, outPos), sym)
                        bitPos := add(bitPos, codeLen)
                        matched := 1
                        break
                    }

                    tPtr := add(tPtr, 6)
                }
                if iszero(matched) { bitPos := add(bitPos, 1) }
            }
        }
    }
}

//  ■ ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
//  Artificial
//  ■ ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━


contract Artificial {
    // ━━━━━━━━━━━━━━━━━ Events
    event ArtificialCreated(address indexed creator, uint256 seed);
    event OwnershipTransferred(address indexed oldOwner, address indexed newOwner);
    event ListedForSale(uint256 value, address indexed fromAddress);
    event SaleCanceled(address indexed fromAddress);
    event SaleCompleted(uint256 value, address indexed fromAddress, address indexed toAddress);
    event Withdrawn(address indexed wallet, uint256 amount);

    // ━━━━━━━━━━━━━━━━━ Errors
    error NotOwner();
    error TransferFailed();
    error InsufficientFunds();
    error NotForSale();
    error NullAddress();

    // ━━━━━━━━━━━━━━━━━ Constants
    uint256 private constant DIM = 32;

    // ━━━━━━━━━━━━━━━━━ Structs
    struct Offer {
        bool active;
        uint256 value;
    }

    // ━━━━━━━━━━━━━━━━━ State
    uint256 public immutable seed;
    address public immutable parent;
    address public owner;

    Offer public currentOffer;
    mapping(address => uint256) public pendingWithdrawals;

    // ━━━━━━━━━━━━━━━━━ Modifiers
    modifier onlyOwner() {
        if (owner != msg.sender) revert NotOwner();
        _;
    }

    // ━━━━━━━━━━━━━━━━━ Constructor
    constructor(uint256 _seed, address _owner) {
        if (_owner == address(0)) revert NullAddress();
        seed = _seed;
        parent = msg.sender;
        owner = _owner;
        emit ArtificialCreated(_owner, _seed);
    }

    function name() public pure returns (string memory) {
        return "Artificial";
    }

    function symbol() public pure returns (string memory) {
        return "A";
    }

    // ━━━━━━━━━━━━━━━━━ Artwork

    function artificial() public view returns (bytes memory pixels) {
        int256[] memory bufA = new int256[](8192);
        int256[] memory bufB = new int256[](2048);

        _seedToLatent(seed, bufA);

        FixedPointMath.denseLayerWithBias(
            bufA, bufB,
            WeightData.get_FC_0_WEIGHT(),
            WeightData.get_FC_0_BIAS(),
            DIM, 256
        );

        FixedPointMath.transposedConv2dFused(
            bufB, bufA,
            WeightData.get_CONV_BLOCKS_0_WEIGHT(),
            WeightData.BIAS_CONV_BLOCKS_0_BIAS,
            16, 16, 4, 4
        );

        FixedPointMath.transposedConv2dFused(
            bufA, bufB,
            WeightData.get_CONV_BLOCKS_2_WEIGHT(),
            WeightData.BIAS_CONV_BLOCKS_2_BIAS,
            16, 8, 8, 8
        );

        FixedPointMath.transposedConv2dFused(
            bufB, bufA,
            WeightData.get_CONV_BLOCKS_4_WEIGHT(),
            WeightData.BIAS_CONV_BLOCKS_4_BIAS,
            8, 8, 16, 16
        );

        FixedPointMath.conv1x1Fused(
            bufA, bufB,
            WeightData.get_OUTPUT_0_WEIGHT(),
            WeightData.BIAS_OUTPUT_0_BIAS,
            8, 1, 32, 32
        );

        pixels = _outputToGrayscale(bufB);
    }

    function artificialHTML() public view returns (string memory) {
        bytes memory px = artificial();

        bytes memory pre = '<!DOCTYPE html><html><head><meta charset="utf-8"><title>Artificial After All</title></head><body style="background:#fff;display:flex;justify-content:center;align-items:center;height:100vh;margin:0"><canvas id="c" width="32" height="32" style="image-rendering:pixelated;width:min(20vw,20vh);height:min(20vw,20vh)"></canvas><script>var h="';
        bytes memory post = '",x=document.getElementById("c").getContext("2d"),g=x.createImageData(32,32),d=g.data,i,v;for(i=0;i<1024;i++)v=parseInt(h.substr(i*2,2),16),d[i*4]=d[i*4+1]=d[i*4+2]=v,d[i*4+3]=255;x.putImageData(g,0,0)</script></body></html>';

        uint256 hexLen = px.length * 2;
        uint256 totalLen = pre.length + hexLen + post.length;
        bytes memory result = new bytes(totalLen);

        assembly {
            let dst := add(result, 32)
            let preLen := mload(pre)
            let postLen := mload(post)

            let preSrc := add(pre, 32)
            for { let i := 0 } lt(i, preLen) { i := add(i, 32) } {
                mstore(add(dst, i), mload(add(preSrc, i)))
            }
            dst := add(dst, preLen)

            mstore(0x00, 0x3031323334353637383961626364656600000000000000000000000000000000)
            let pxPtr := add(px, 32)
            for { let i := 0 } lt(i, 1024) { i := add(i, 1) } {
                let b := byte(0, mload(add(pxPtr, i)))
                mstore8(dst, byte(shr(4, b), mload(0x00)))
                mstore8(add(dst, 1), byte(and(b, 0x0f), mload(0x00)))
                dst := add(dst, 2)
            }

            let postSrc := add(post, 32)
            for { let i := 0 } lt(i, postLen) { i := add(i, 32) } {
                mstore(add(dst, i), mload(add(postSrc, i)))
            }
        }

        return string(result);
    }

    function _seedToLatent(uint256 _seed, int256[] memory buf) internal pure {
        assembly {
            let ptr := add(buf, 32)
            mstore(0x00, _seed)
            for { let batch := 0 } lt(batch, 4) { batch := add(batch, 1) } {
                mstore(0x20, batch)
                let hash := keccak256(0x00, 64)
                let base := mul(batch, 8)
                for { let j := 0 } lt(j, 8) { j := add(j, 1) } {
                    let val := signextend(0, and(shr(mul(j, 8), hash), 0xFF))
                    mstore(add(ptr, mul(add(base, j), 32)), val)
                }
            }
        }
    }

    function _outputToGrayscale(int256[] memory x) internal pure returns (bytes memory pixels) {
        uint256 count = DIM * DIM;
        pixels = new bytes(count);

        assembly {
            let xPtr := add(x, 32)
            let pPtr := add(pixels, 32)

            let sumAbs := 0
            for { let i := 0 } lt(i, count) { i := add(i, 1) } {
                let v := mload(add(xPtr, mul(i, 32)))
                if slt(v, 0) { v := sub(0, v) }
                if slt(v, 0) { v := 0x7FFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFF }
                sumAbs := add(sumAbs, v)
            }
            let meanAbs := div(sumAbs, count)
            if iszero(meanAbs) { meanAbs := 1 }

            let denom := mul(3, meanAbs)

            mstore(0x100, 0x0008020a0c040e06030b01090f070d050008020a0c040e06030b01090f070d05)

            for { let i := 0 } lt(i, count) { i := add(i, 1) } {
                let val := mload(add(xPtr, mul(i, 32)))

                let pixel := add(sdiv(mul(val, 256), denom), 128)
                if slt(pixel, 0) { pixel := 0 }
                if gt(pixel, 255) { pixel := 255 }

                if lt(pixel, 150) {
                    pixel := div(mul(pixel, 6), 10)
                }

                let row := and(div(i, 32), 3)
                let col := and(i, 3)
                let idx := add(mul(row, 4), col)
                let thr := mul(byte(idx, mload(0x100)), 16)
                let lvl := div(add(mul(pixel, 32), thr), 256)
                if gt(lvl, 31) { lvl := 31 }
                pixel := div(mul(lvl, 255), 31)

                mstore8(add(pPtr, i), pixel)
            }

            for { let i := 0 } lt(i, 32) { i := add(i, 1) } {
                mstore8(add(pPtr, i), 255)
                mstore8(add(pPtr, add(992, i)), 255)
                mstore8(add(pPtr, mul(i, 32)), 255)
                mstore8(add(pPtr, add(mul(i, 32), 31)), 255)
            }
        }
    }

    // ━━━━━━━━━━━━━━━━━ Marketplace

    function transferOwnership(address newOwner) public onlyOwner {
        if (newOwner == address(0)) revert NullAddress();
        if (currentOffer.active) {
            currentOffer = Offer({active: false, value: 0});
            emit SaleCanceled(msg.sender);
        }
        _transferOwnership(newOwner);
    }

    function listForSale(uint256 salePriceInWei) public onlyOwner {
        currentOffer = Offer({active: true, value: salePriceInWei});
        emit ListedForSale(salePriceInWei, msg.sender);
    }

    function cancelFromSale() public onlyOwner {
        currentOffer = Offer({active: false, value: 0});
        emit SaleCanceled(msg.sender);
    }

    function buyNow() public payable {
        if (!currentOffer.active) revert NotForSale();
        if (msg.value != currentOffer.value) revert InsufficientFunds();

        currentOffer = Offer({active: false, value: 0});
        pendingWithdrawals[owner] += msg.value;

        emit SaleCompleted(msg.value, owner, msg.sender);
        _transferOwnership(msg.sender);
    }

    function withdraw() public {
        uint256 amount = pendingWithdrawals[msg.sender];
        pendingWithdrawals[msg.sender] = 0;

        (bool success,) = msg.sender.call{value: amount}("");
        if (!success) revert TransferFailed();
        emit Withdrawn(msg.sender, amount);
    }

    function _transferOwnership(address newOwner) internal {
        address oldOwner = owner;
        owner = newOwner;
        emit OwnershipTransferred(oldOwner, newOwner);
    }

}

//  ■ ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
//  Factory
//  ■ ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

contract ArtificialAfterAll {
    // ━━━━━━━━━━━━━━━━━ Events
    event Created(address indexed artpiece, address indexed minter, uint256 seed);

    // ━━━━━━━━━━━━━━━━━ Errors
    error NotArtist();
    error SoldOut();
    error WrongAmount();
    error TransferFailed();

    // ━━━━━━━━━━━━━━━━━ Constants
    uint256 public constant thisMany = 256;
    uint256 public constant thisMuch = 0.01 ether;
    uint256 public constant thisForArtist = 64;

    // ━━━━━━━━━━━━━━━━━ State
    address public immutable artist;
    uint256 private _created;
    mapping(address => bool) public isArtificial;

    // ━━━━━━━━━━━━━━━━━ Constructor
    constructor() {
        artist = msg.sender;
    }

    // ━━━━━━━━━━━━━━━━━ Create

    function createArtificial() external payable {
        if (_created >= thisMany) revert SoldOut();

        if (_created < thisForArtist) {
            if (msg.sender != artist) revert NotArtist();
            if (msg.value != 0) revert WrongAmount();
        } else {
            if (msg.value != thisMuch) revert WrongAmount();
        }

        _created++;

        uint256 seed = uint256(keccak256(abi.encodePacked(block.prevrandao, msg.sender, _created)));

        Artificial piece = new Artificial(seed, msg.sender);
        isArtificial[address(piece)] = true;

        emit Created(address(piece), msg.sender, seed);
    }

    // ━━━━━━━━━━━━━━━━━ Collect

    function collect() external {
        if (msg.sender != artist) revert NotArtist();

        uint256 balance = address(this).balance;
        (bool success,) = artist.call{value: balance}("");
        if (!success) revert TransferFailed();
    }

    // ━━━━━━━━━━━━━━━━━ View

    function name() external pure returns (string memory) {
        return "Artificial After All";
    }

    function symbol() external pure returns (string memory) {
        return "AAA";
    }
}