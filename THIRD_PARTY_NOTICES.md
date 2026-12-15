# Third-party notices

## FinDVer

The evaluation uses the 700 claims in the [FinDVer](https://github.com/yilunzhao/FinDVer) testmini split. Claim identifiers, reference labels, filing excerpts and related benchmark records appear in the [frozen supplement](results/frozen_supplement/). The companion archive includes the testmini data, parsed filings and original license notices. It retains the source URL for each filing.

The [FinDVer license](results/frozen_supplement/FinDVer-LICENSE.txt) is reproduced below.

MIT License

Copyright (c) 2024 Yilun Zhao

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.

## Reference tokenizer

The companion data archive includes a reference tokenizer, copyright 2024 Alibaba Cloud, under the Apache License 2.0. Its license is in `data/reference_tokenizer/LICENSE`. The release uses JSON Unicode escapes for a small number of vocabulary strings. The decoded vocabulary and token IDs are unchanged.

## Inference dependencies

The online engine uses the packages listed in [requirements.lock](requirements.lock). Each package retains its own license. The offline paper verifier uses only the Python standard library.
