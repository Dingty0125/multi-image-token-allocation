# What margins and linked grades determine

[All experiments](../RESULTS.md) · [Reproduction guide](../README.md)

- [Attainment on all 186 receipt pairs.](#witness)
- [One width.](#margins)
- [Two widths.](#links)
- [Which signs follow from the observed grades?](#release-sign)
- [Observed changes and two outer bounds on S.](#release-mass)
- [Sharp limits on the shared contribution S in points.](#release-sharp)
- [Which questions supplied the shift on two-page MP-DocVQA?](#credit-turnover)

## witness

**Attainment on all 186 receipt pairs.** Original 7B, parsed amounts, 384 sites. Each hexadecimal digit gives $8b+4o+2m+c$ for one request, so digits 4, 5, 6 and 7 are precisely the gains. Each eight-digit word sorts the outcomes for one pair. Read the three words for each pair ID as the minimizing construction, the measured grades and the maximizing construction. To attach any word to the aligned requests, match the higher two bits within that pair and assign ties in any order. Group IDs start at zero. Only the middle column of each block is measured.

| ID | Min. | Obs. | Max. | ID | Min. | Obs. | Max. | ID | Min. | Obs. | Max. |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | `00225AFF` | `002278FF` | `00027AFF` | 62 | `00007EFF` | `00006FFF` | `00007EFF` | 124 | `02AFFFFF` | `02AFFFFF` | `02AFFFFF` |
| 1 | `00EFFFFF` | `00EFFFFF` | `00EFFFFF` | 63 | `00248FFF` | `00068FFF` | `0004AFFF` | 125 | `4BEEEFFF` | `4AEEFFFF` | `6ACEFFFF` |
| 2 | `000FFFFF` | `000FFFFF` | `000FFFFF` | 64 | `0249FFFF` | `025ADFFF` | `007ADFFF` | 126 | `0FFFFFFF` | `0FFFFFFF` | `2DFFFFFF` |
| 3 | `000002FF` | `000002FF` | `000002FF` | 65 | `0000EFFF` | `0000EFFF` | `0000EFFF` | 127 | `EEFFFFFF` | `EEFFFFFF` | `EEFFFFFF` |
| 4 | `02EEFFFF` | `02EEFFFF` | `02EEFFFF` | 66 | `00567FFF` | `00567FFF` | `00567FFF` | 128 | `2299EEFF` | `00AAFFFF` | `00AAFFFF` |
| 5 | `0002AFFF` | `0002BEFF` | `0002AFFF` | 67 | `002FFFFF` | `002FFFFF` | `002FFFFF` | 129 | `007FFFFF` | `007FFFFF` | `007FFFFF` |
| 6 | `000EFFFF` | `000EFFFF` | `002CFFFF` | 68 | `0000DFFF` | `0000DFFF` | `0000DFFF` | 130 | `07EEFFFF` | `06EFFFFF` | `07EEFFFF` |
| 7 | `004AFFFF` | `004AFFFF` | `004AFFFF` | 69 | `000022FF` | `000122EF` | `000022FF` | 131 | `299AAEEF` | `08AAAFFF` | `1AAAADEF` |
| 8 | `04FFFFFF` | `05EFFFFF` | `04FFFFFF` | 70 | `57EEFFFF` | `56EFFFFF` | `67CFFFFF` | 132 | `002447FF` | `000566FF` | `002456FF` |
| 9 | `002569FF` | `00157AEF` | `00156AFF` | 71 | `005EEFFF` | `004EFFFF` | `024DEFFF` | 133 | `0225689F` | `000679AF` | `00156AAF` |
| 10 | `056FFFFF` | `056FFFFF` | `056FFFFF` | 72 | `005DFFFF` | `014DFFFF` | `014DFFFF` | 134 | `00EEFFFF` | `00EEFFFF` | `00EEFFFF` |
| 11 | `008EFFFF` | `008EFFFF` | `00ADEFFF` | 73 | `567BFFFF` | `577AFFFF` | `777ADFFF` | 135 | `007EFFFF` | `025EFFFF` | `007EFFFF` |
| 12 | `24EEFFFF` | `26CEFFFF` | `06EEFFFF` | 74 | `00002FFF` | `00002FFF` | `00002FFF` | 136 | `EEFFFFFF` | `EEFFFFFF` | `EEFFFFFF` |
| 13 | `00000007` | `00000025` | `00000007` | 75 | `EEFFFFFF` | `EEFFFFFF` | `EEFFFFFF` | 137 | `EFFFFFFF` | `EFFFFFFF` | `EFFFFFFF` |
| 14 | `0229EEFF` | `002AEFFF` | `022ADEFF` | 76 | `2277EEFF` | `2266FFFF` | `2266FFFF` | 138 | `00EEFFFF` | `00EEFFFF` | `00EEFFFF` |
| 15 | `008BFFFF` | `009BEFFF` | `01AADFFF` | 77 | `000004DF` | `000004DF` | `000004DF` | 139 | `0224789F` | `00047ABF` | `00156AAF` |
| 16 | `00DEFFFF` | `02CDFFFF` | `00DEFFFF` | 78 | `02FFFFFF` | `02FFFFFF` | `02FFFFFF` | 140 | `EEFFFFFF` | `EEFFFFFF` | `EEFFFFFF` |
| 17 | `058EEEEF` | `048EEEFF` | `04ADEEEF` | 79 | `00FFFFFF` | `00FFFFFF` | `00FFFFFF` | 141 | `02557FFF` | `12556FFF` | `01567FFF` |
| 18 | `0024EFFF` | `0025EEFF` | `0006EFFF` | 80 | `02EFFFFF` | `02EFFFFF` | `02EFFFFF` | 142 | `027FFFFF` | `227DFFFF` | `027FFFFF` |
| 19 | `02888FFF` | `0088AFFF` | `00AAADDF` | 81 | `00029EFF` | `0000BEFF` | `0000AFFF` | 143 | `00EFFFFF` | `00EFFFFF` | `00EFFFFF` |
| 20 | `00579EFF` | `00569FFF` | `0156ADFF` | 82 | `0005EFFF` | `0004FFFF` | `0005EFFF` | 144 | `00005FFF` | `00005FFF` | `00014FFF` |
| 21 | `008EFFFF` | `008EFFFF` | `00ADEFFF` | 83 | `00EFFFFF` | `00EFFFFF` | `00EFFFFF` | 145 | `0000049A` | `0000058A` | `0000148A` |
| 22 | `EEEFFFFF` | `EEEFFFFF` | `EEEFFFFF` | 84 | `0005EFFF` | `0025CFFF` | `0004FFFF` | 146 | `0025EFFF` | `0025EFFF` | `0006FFFF` |
| 23 | `9EEFFFFF` | `8EFFFFFF` | `ACFFFFFF` | 85 | `EFFFFFFF` | `EFFFFFFF` | `EFFFFFFF` | 147 | `EEFFFFFF` | `EEFFFFFF` | `EEFFFFFF` |
| 24 | `067AFFFF` | `247AFFFF` | `067AFFFF` | 86 | `EEFFFFFF` | `EEFFFFFF` | `EEFFFFFF` | 148 | `244FFFFF` | `245EFFFF` | `046FFFFF` |
| 25 | `0005DFFF` | `0005DFFF` | `0014DFFF` | 87 | `24EFFFFF` | `25EEFFFF` | `06EFFFFF` | 149 | `022568FF` | `002678FF` | `00067AFF` |
| 26 | `24EFFFFF` | `24EFFFFF` | `06EFFFFF` | 88 | `000004FF` | `000024DF` | `000004FF` | 150 | `456FFFFF` | `567CFFFF` | `456FFFFF` |
| 27 | `0055DFFF` | `0055DFFF` | `0077DDDF` | 89 | `04CDFFFF` | `04DDEFFF` | `04CDFFFF` | 151 | `00EEEFFF` | `00EEEFFF` | `00EEEFFF` |
| 28 | `000005AA` | `000005AA` | `000005AA` | 90 | `0022FFFF` | `0022FFFF` | `0022FFFF` | 152 | `00456FFF` | `01456EFF` | `00456FFF` |
| 29 | `2EEFFFFF` | `2EEFFFFF` | `2EEFFFFF` | 91 | `000000FF` | `000000FF` | `000000FF` | 153 | `0000FFFF` | `0000FFFF` | `0000FFFF` |
| 30 | `011227FF` | `011227FF` | `011227FF` | 92 | `00045FFF` | `00045FFF` | `00045FFF` | 154 | `00004559` | `00004559` | `00114458` |
| 31 | `02EFFFFF` | `02EFFFFF` | `02EFFFFF` | 93 | `077EFFFF` | `247FFFFF` | `166FFFFF` | 155 | `000057FF` | `000057FF` | `000147FF` |
| 32 | `224AFFFF` | `226ADFFF` | `026AFFFF` | 94 | `0225EEFF` | `0026EFFF` | `0026EFFF` | 156 | `0002EFFF` | `0012EEFF` | `0002EFFF` |
| 33 | `00255699` | `0115568A` | `111445AA` | 95 | `002EFFFF` | `002EFFFF` | `002EFFFF` | 157 | `00AFFFFF` | `00AFFFFF` | `00AFFFFF` |
| 34 | `025EFFFF` | `006FFFFF` | `007EFFFF` | 96 | `000FFFFF` | `000FFFFF` | `000FFFFF` | 158 | `00002FFF` | `00002FFF` | `00002FFF` |
| 35 | `002249FF` | `00007AFF` | `00007AFF` | 97 | `005DEEFF` | `004DEFFF` | `014DEEFF` | 159 | `EEFFFFFF` | `EEFFFFFF` | `EEFFFFFF` |
| 36 | `00248FFF` | `00258EFF` | `0004AFFF` | 98 | `00056AFF` | `002669DF` | `00056AFF` | 160 | `0055667F` | `0055667F` | `0055667F` |
| 37 | `9EEFFFFF` | `8EFFFFFF` | `ACFFFFFF` | 99 | `04EFFFFF` | `04EFFFFF` | `06DEFFFF` | 161 | `00056FFF` | `00156EFF` | `00056FFF` |
| 38 | `02459AFF` | `01478AFF` | `0156AADF` | 100 | `000DDEFF` | `000DDEFF` | `002DDDEF` | 162 | `0007FFFF` | `0016FFFF` | `0016FFFF` |
| 39 | `029EFFFF` | `02ADFFFF` | `00AFFFFF` | 101 | `0EFFFFFF` | `0EFFFFFF` | `2DEFFFFF` | 163 | `26EFFFFF` | `26EFFFFF` | `26EFFFFF` |
| 40 | `05EFFFFF` | `04FFFFFF` | `24DFFFFF` | 102 | `04AEFFFF` | `068EFFFF` | `04AEFFFF` | 164 | `02EEFFFF` | `02EEFFFF` | `02EEFFFF` |
| 41 | `000FFFFF` | `002DFFFF` | `002DFFFF` | 103 | `02556FFF` | `02556FFF` | `00477FFF` | 165 | `000004DF` | `000004DF` | `000004DF` |
| 42 | `000007FF` | `000025FF` | `000007FF` | 104 | `000455FF` | `001445FF` | `001456DF` | 166 | `0000DFFF` | `0000DFFF` | `0000DFFF` |
| 43 | `EEFFFFFF` | `EEFFFFFF` | `EEFFFFFF` | 105 | `0022559F` | `0002579F` | `001156AF` | 167 | `0028EFFF` | `000AEFFF` | `000AEFFF` |
| 44 | `02555FFF` | `12555EFF` | `00777DDF` | 106 | `0045558F` | `0045559E` | `114445AD` | 168 | `000045FF` | `000045FF` | `000056DF` |
| 45 | `0057FFFF` | `1245FFFF` | `0057FFFF` | 107 | `002569FF` | `00056BFF` | `00156AFF` | 169 | `0048EFFF` | `0048EFFF` | `004ACFFF` |
| 46 | `005DEEFF` | `004DEFFF` | `005DEEFF` | 108 | `000555EF` | `000455FF` | `000567DD` | 170 | `245FFFFF` | `245FFFFF` | `056FFFFF` |
| 47 | `BEEFFFFF` | `AEFFFFFF` | `AEFFFFFF` | 109 | `0000DFFF` | `0000DFFF` | `0000DFFF` | 171 | `0027FFFF` | `0027FFFF` | `0027FFFF` |
| 48 | `059AFFFF` | `059BEFFF` | `15AADFFF` | 110 | `EFFFFFFF` | `EFFFFFFF` | `EFFFFFFF` | 172 | `0045DEFF` | `0146CDFF` | `0046DDFF` |
| 49 | `005FFFFF` | `014FFFFF` | `014FFFFF` | 111 | `045CDFFF` | `045CDFFF` | `056DDDEF` | 173 | `008FFFFF` | `008FFFFF` | `00ADFFFF` |
| 50 | `26EFFFFF` | `26EFFFFF` | `26EFFFFF` | 112 | `00027EFF` | `00026FFF` | `00026FFF` | 174 | `002EFFFF` | `002EFFFF` | `002EFFFF` |
| 51 | `0044EFFF` | `0045EEFF` | `0044EFFF` | 113 | `00CFFFFF` | `00DEFFFF` | `00CFFFFF` | 175 | `24447EEF` | `04667CEF` | `04466EFF` |
| 52 | `00024FFF` | `00006FFF` | `00006FFF` | 114 | `0007FFFF` | `0025FFFF` | `0007FFFF` | 176 | `022EFFFF` | `022EFFFF` | `022EFFFF` |
| 53 | `00EFFFFF` | `00EFFFFF` | `00EFFFFF` | 115 | `001555FF` | `001555FF` | `111456DF` | 177 | `2456EFFF` | `2456EFFF` | `0467EFFF` |
| 54 | `7EEFFFFF` | `6EFFFFFF` | `6EFFFFFF` | 116 | `000005FF` | `000005FF` | `000014FF` | 178 | `EEFFFFFF` | `EEFFFFFF` | `EEFFFFFF` |
| 55 | `2255EFFF` | `0247FFFF` | `0067FFFF` | 117 | `BBEEFFFF` | `AAFFFFFF` | `AAFFFFFF` | 179 | `00EEFFFF` | `00EEFFFF` | `00EEFFFF` |
| 56 | `0002FFFF` | `0002FFFF` | `0002FFFF` | 118 | `77EEFFFF` | `67EFFFFF` | `77EEFFFF` | 180 | `449DFFFF` | `449DFFFF` | `47ADDDFF` |
| 57 | `2259EEFF` | `0269EFFF` | `024AFFFF` | 119 | `02EFFFFF` | `02EFFFFF` | `02EFFFFF` | 181 | `2225EFFF` | `0226FFFF` | `0226FFFF` |
| 58 | `0EEFFFFF` | `2CEFFFFF` | `0EEFFFFF` | 120 | `00055FFF` | `00255DFF` | `01144FFF` | 182 | `0299EEFF` | `00ABCFFF` | `00AADFFF` |
| 59 | `0224FFFF` | `0026FFFF` | `0026FFFF` | 121 | `00004DFF` | `00004DFF` | `00004DFF` | 183 | `00244EFF` | `00244EFF` | `00046EFF` |
| 60 | `00456FFF` | `01456EFF` | `00456FFF` | 122 | `EEFFFFFF` | `EEFFFFFF` | `EEFFFFFF` | 184 | `00000249` | `0000014A` | `0000014A` |
| 61 | `009EEFFF` | `008EFFFF` | `00ACFFFF` | 123 | `44EFFFFF` | `46DEFFFF` | `44EFFFFF` | 185 | `2255668F` | `025566AF` | `006677AD` |


## margins

**One width.** Additional receipts, 1,488 requests. The four cells are M,C outcomes on gains. $D$ counts 10 minus 01. Keep B and O aligned. The last three columns give attained extremes of $D$ given six pooled two-way tables, those tables plus the four totals in each pair, or all six tables within each pair. D and L grade by amount and literal string. F1 and N1 use 96 sites at totals 384 and 96. Run 4 uses 384 sites at total 384.

| Size | Grade | Layout | Run | Gains | 00 | 01 | 10 | 11 | D | Pooled | Combined | Per pair |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 3B | D | Sweep | F1 | 487 | 61 | 321 | 13 | 92 | -308 | [-341,-297] | [-324,-301] | [-309,-308] |
|  |  |  | N1 | 431 | 75 | 256 | 22 | 78 | -234 | [-270,-219] | [-250,-225] | [-235,-234] |
|  |  |  | 4 | 380 | 58 | 26 | 166 | 130 | 140 | [100,159] | [108,159] | [135,144] |
|  |  | Repeat | F1 | 493 | 63 | 324 | 12 | 94 | -312 | [-341,-303] | [-325,-305] | [-312,-312] |
|  |  |  | N1 | 435 | 75 | 261 | 18 | 81 | -243 | [-278,-231] | [-257,-236] | [-244,-243] |
|  |  |  | 4 | 379 | 60 | 26 | 162 | 131 | 136 | [95,156] | [105,155] | [132,138] |
| 3B | L | Sweep | F1 | 463 | 80 | 291 | 20 | 72 | -271 | [-305,-262] | [-288,-266] | [-271,-271] |
|  |  |  | N1 | 415 | 86 | 242 | 19 | 68 | -223 | [-254,-213] | [-235,-216] | [-223,-223] |
|  |  |  | 4 | 366 | 63 | 21 | 166 | 116 | 145 | [113,169] | [118,169] | [142,149] |
|  |  | Repeat | F1 | 465 | 81 | 292 | 21 | 71 | -271 | [-304,-264] | [-284,-266] | [-271,-271] |
|  |  |  | N1 | 418 | 85 | 248 | 17 | 68 | -231 | [-263,-223] | [-239,-226] | [-231,-231] |
|  |  |  | 4 | 364 | 63 | 21 | 164 | 116 | 143 | [108,168] | [113,166] | [140,145] |
| 7B | D | Sweep | F1 | 456 | 42 | 328 | 14 | 72 | -314 | [-362,-295] | [-336,-304] | [-314,-314] |
|  |  |  | N1 | 517 | 48 | 366 | 12 | 91 | -354 | [-389,-344] | [-371,-345] | [-354,-354] |
|  |  |  | 4 | 183 | 46 | 67 | 47 | 23 | -20 | [-79,26] | [-55,24] | [-21,-18] |
|  |  | Repeat | F1 | 460 | 42 | 330 | 15 | 73 | -315 | [-363,-293] | [-337,-304] | [-315,-315] |
|  |  |  | N1 | 515 | 47 | 366 | 12 | 90 | -354 | [-388,-342] | [-371,-345] | [-354,-354] |
|  |  |  | 4 | 184 | 50 | 63 | 48 | 23 | -15 | [-75,35] | [-52,33] | [-16,-12] |
| 7B | L | Sweep | F1 | 422 | 93 | 257 | 30 | 42 | -227 | [-280,-208] | [-256,-212] | [-228,-227] |
|  |  |  | N1 | 443 | 113 | 248 | 35 | 47 | -213 | [-260,-203] | [-236,-206] | [-213,-213] |
|  |  |  | 4 | 178 | 49 | 65 | 46 | 18 | -19 | [-82,40] | [-63,33] | [-19,-15] |
|  |  | Repeat | F1 | 425 | 91 | 257 | 32 | 45 | -225 | [-277,-211] | [-253,-214] | [-226,-225] |
|  |  |  | N1 | 430 | 115 | 240 | 30 | 45 | -210 | [-259,-200] | [-234,-203] | [-210,-210] |
|  |  |  | 4 | 185 | 56 | 61 | 48 | 20 | -13 | [-86,38] | [-58,31] | [-13,-8] |


## links

**Two widths.** Observed common gains, forward and reverse counts and their difference on the binary original sweeps at 96 and 384 sites. Each bracket gives the attainable signed counts if links are progressively restored, starting from complete four-bit histograms at each width. Test and Train denote receipts. D and L are default and literal grades. F and N are fixed and native totals. These ranges have no sampling interpretation.

| Panel | Size | Grade | Total | Both | Fwd. | Rev. | Net | Pooled | Per pair | Linked B,O | Common |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Photo | 3B | D | F | 96 | 16 | 0 | 16 | [-28,88] | [-1,26] | [11,23] | [16,17] |
|  |  |  | N | 102 | 15 | 1 | 14 | [-28,80] | [-2,19] | [8,18] | [14,15] |
|  |  | L | F | 96 | 16 | 0 | 16 | [-28,88] | [-1,26] | [11,23] | [16,17] |
|  |  |  | N | 102 | 15 | 1 | 14 | [-28,80] | [-2,19] | [8,18] | [14,15] |
| Photo | 7B | D | F | 43 | 5 | 1 | 4 | [-12,58] | [-2,14] | [-2,11] | [4,4] |
|  |  |  | N | 36 | 2 | 0 | 2 | [-12,58] | [0,12] | [1,10] | [2,2] |
|  |  | L | F | 43 | 5 | 1 | 4 | [-12,58] | [-2,14] | [-2,11] | [4,4] |
|  |  |  | N | 36 | 2 | 0 | 2 | [-12,58] | [0,12] | [1,10] | [2,2] |
| Test | 3B | D | F | 31 | 8 | 0 | 8 | [-7,36] | [0,21] | [5,16] | [8,8] |
|  |  |  | N | 27 | 9 | 0 | 9 | [-7,36] | [0,18] | [5,16] | [9,9] |
|  |  | L | F | 32 | 9 | 0 | 9 | [-7,39] | [0,19] | [5,15] | [9,9] |
|  |  |  | N | 28 | 9 | 0 | 9 | [-9,37] | [0,18] | [5,17] | [9,9] |
| Test | 7B | D | F | 8 | 3 | 0 | 3 | [-1,8] | [0,6] | [1,3] | [3,3] |
|  |  |  | N | 8 | 3 | 0 | 3 | [-1,8] | [1,6] | [1,3] | [3,3] |
|  |  | L | F | 10 | 3 | 0 | 3 | [-4,7] | [-1,6] | [0,5] | [3,3] |
|  |  |  | N | 8 | 3 | 0 | 3 | [-6,7] | [-2,6] | [-1,4] | [3,3] |
| Train | 3B | D | F | 149 | 55 | 0 | 55 | [-13,166] | [7,100] | [21,83] | [53,61] |
|  |  |  | N | 127 | 37 | 0 | 37 | [-22,166] | [2,87] | [14,64] | [35,41] |
|  |  | L | F | 141 | 55 | 0 | 55 | [-20,166] | [8,97] | [26,80] | [51,61] |
|  |  |  | N | 117 | 37 | 0 | 37 | [-19,166] | [4,81] | [20,58] | [35,39] |
| Train | 7B | D | F | 64 | 10 | 0 | 10 | [-14,47] | [-4,32] | [3,22] | [10,11] |
|  |  |  | N | 65 | 12 | 0 | 12 | [-12,47] | [0,29] | [7,21] | [12,13] |
|  |  | L | F | 72 | 9 | 0 | 9 | [-30,46] | [-3,33] | [3,23] | [6,12] |
|  |  |  | N | 69 | 12 | 0 | 12 | [-35,46] | [-4,29] | [4,23] | [10,13] |


## release-sign

**Which signs follow from the observed grades?** Each column counts positive signs in 16 comparisons for common gains (Same, $S$) or entry and exit (In/out, $E$). To separate group tables add whether any request improves twice (Any), how many (Count), or the B and O links. The final row uses all links. The two remaining literal Same values are negative.

| Records | Default / Same | Default / In/out | Literal / Same | Literal / In/out |
| --- | ---: | ---: | ---: | ---: |
| Separate | 4 | 13 | 2 | 14 |
| Any | 12 | 16 | 12 | 16 |
| Count | 12 | 16 | 12 | 16 |
| B and O | 15 | 16 | 12 | 16 |
| All links | 16 | 16 | 14 | 16 |


## release-mass

**Observed changes and two outer bounds on $S$.** Grading uses the default score (D) or literal strings (L). F and N denote fixed and native totals. Test and Train denote the original and additional receipts. Groups gives the number of groups with $J>0$. We sum $J$ across groups and count requests among them with disjoint gain intervals (No $t$). Net gives $\Delta H=S+E$ in points. Pooled applies the two inequalities to panel totals. By group gives the average of group bounds. These last two columns can be loose.

| Gr. | Panel | Size | Path | Groups | $\sum J$ | No t | Net | S | E | Pooled | By group |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| D | Photo | 3B | F | 52 | 96 | 0 | 11.40 | 6.43 | 4.96 | [-13.42,28.40] | [-3.77,13.69] |
| D | Photo | 3B | N | 53 | 102 | 0 | 9.74 | 6.25 | 3.49 | [-13.42,27.21] | [-4.69,12.59] |
| D | Photo | 7B | F | 38 | 43 | 0 | 6.43 | 2.94 | 3.49 | [-6.25,14.71] | [-2.39,7.72] |
| D | Photo | 7B | N | 33 | 36 | 0 | 6.89 | 2.11 | 4.78 | [-6.25,14.71] | [-2.39,6.99] |
| D | Test | 3B | F | 20 | 31 | 0 | 21.18 | 11.11 | 10.07 | [-19.10,38.89] | [-5.56,27.08] |
| D | Test | 3B | N | 16 | 27 | 0 | 19.79 | 10.42 | 9.38 | [-15.97,38.89] | [-3.82,22.92] |
| D | Test | 7B | F | 6 | 8 | 0 | 19.10 | 3.47 | 15.62 | [-5.21,10.07] | [-2.43,9.38] |
| D | Test | 7B | N | 6 | 8 | 0 | 21.53 | 3.82 | 17.71 | [-5.21,10.07] | [-2.43,8.68] |
| D | Doc. | 3B | F | 22 | 28 | 9 | 8.23 | 0.42 | 7.81 | [-6.51,4.79] | [-2.28,2.77] |
| D | Doc. | 3B | N | 23 | 28 | 7 | 8.17 | 0.23 | 7.93 | [-6.41,4.79] | [-2.64,2.88] |
| D | Doc. | 7B | F | 29 | 32 | 13 | 9.34 | 0.58 | 8.76 | [-4.82,2.65] | [-1.13,1.98] |
| D | Doc. | 7B | N | 25 | 26 | 13 | 8.11 | 0.65 | 7.47 | [-5.06,2.65] | [-1.43,1.85] |
| D | Train | 3B | F | 78 | 149 | 0 | 30.11 | 12.30 | 17.81 | [-12.03,34.95] | [-3.76,22.51] |
| D | Train | 3B | N | 67 | 127 | 0 | 25.13 | 9.07 | 16.06 | [-13.24,34.95] | [-4.17,20.56] |
| D | Train | 7B | F | 48 | 64 | 0 | 19.76 | 3.29 | 16.47 | [-9.54,10.95] | [-3.36,8.40] |
| D | Train | 7B | N | 48 | 65 | 0 | 22.45 | 3.36 | 19.09 | [-10.95,10.95] | [-3.90,7.80] |
| L | Photo | 3B | F | 52 | 96 | 0 | 11.40 | 6.43 | 4.96 | [-13.42,28.40] | [-3.77,13.69] |
| L | Photo | 3B | N | 53 | 102 | 0 | 9.74 | 6.25 | 3.49 | [-13.42,27.21] | [-4.69,12.59] |
| L | Photo | 7B | F | 38 | 43 | 0 | 6.43 | 2.94 | 3.49 | [-6.25,14.71] | [-2.39,7.72] |
| L | Photo | 7B | N | 33 | 36 | 0 | 6.89 | 2.11 | 4.78 | [-6.25,14.71] | [-2.39,6.99] |
| L | Test | 3B | F | 19 | 32 | 0 | 21.88 | 11.81 | 10.07 | [-19.44,40.28] | [-5.56,25.69] |
| L | Test | 3B | N | 17 | 28 | 0 | 19.10 | 10.42 | 8.68 | [-18.40,37.85] | [-3.47,21.88] |
| L | Test | 7B | F | 10 | 10 | 0 | 11.46 | 1.74 | 9.72 | [-8.68,7.99] | [-4.51,6.94] |
| L | Test | 7B | N | 8 | 8 | 0 | 11.11 | 1.74 | 9.38 | [-8.68,7.99] | [-4.17,6.94] |
| L | Doc. | 3B | F | 10 | 10 | 0 | 3.49 | -0.16 | 3.65 | [-4.87,4.77] | [-1.28,1.90] |
| L | Doc. | 3B | N | 13 | 13 | 0 | 4.50 | -0.22 | 4.72 | [-4.61,4.77] | [-1.93,2.43] |
| L | Doc. | 7B | F | 7 | 7 | 0 | 5.63 | 0.67 | 4.96 | [-2.59,3.02] | [-0.50,1.46] |
| L | Doc. | 7B | N | 7 | 7 | 0 | 5.17 | 0.73 | 4.44 | [-3.44,3.02] | [-0.84,1.76] |
| L | Train | 3B | F | 75 | 141 | 0 | 27.96 | 11.22 | 16.73 | [-12.90,34.34] | [-3.90,20.90] |
| L | Train | 3B | N | 63 | 117 | 0 | 24.73 | 8.74 | 15.99 | [-12.90,34.34] | [-3.76,18.75] |
| L | Train | 7B | F | 54 | 72 | 0 | 13.98 | 3.43 | 10.55 | [-13.10,10.69] | [-3.63,8.94] |
| L | Train | 7B | N | 56 | 69 | 0 | 13.04 | 3.63 | 9.41 | [-13.24,10.69] | [-4.10,8.74] |


## release-sharp

**Sharp limits on the shared contribution $S$ in points.** Settings and net changes appear in [release-mass](links.md#release-mass). Each column keeps the separate grade tables by group. Any adds the bit $\mathbf{1}\{J>0\}$ per group. Count gives $J$. B and O retains the matched baseline and joint outcomes. For each interval $[a,b]$, the limits on $E$ are $[\mathrm{Net}-b,\mathrm{Net}-a]$. Endpoints hold separately. The sign test uses exact values before rounding.

| Gr. | Panel | Size | Path | Separate | Any | Count | B and O |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| D | Photo | 3B | F | [-1.19,10.94] | [1.10,8.92] | [5.15,8.27] | [5.15,8.27] |
| D | Photo | 3B | N | [-1.84,10.39] | [0.18,8.64] | [4.23,7.72] | [4.23,7.72] |
| D | Photo | 7B | F | [-1.19,6.25] | [0.64,4.87] | [1.10,4.14] | [1.10,4.14] |
| D | Photo | 7B | N | [-0.83,5.61] | [0.92,3.86] | [1.19,3.22] | [1.19,3.22] |
| D | Test | 3B | F | [0.00,22.57] | [4.86,20.49] | [8.33,16.32] | [8.33,16.32] |
| D | Test | 3B | N | [0.00,20.49] | [4.17,16.32] | [7.29,14.24] | [7.29,14.24] |
| D | Test | 7B | F | [0.35,7.99] | [1.74,4.86] | [2.43,3.82] | [2.43,3.82] |
| D | Test | 7B | N | [1.74,7.64] | [2.43,4.86] | [2.43,3.82] | [2.43,3.82] |
| D | Doc. | 3B | F | [-1.19,1.61] | [-0.32,1.10] | [-0.26,1.07] | [0.12,0.70] |
| D | Doc. | 3B | N | [-1.63,1.64] | [-0.62,1.13] | [-0.52,1.11] | [-0.06,0.77] |
| D | Doc. | 7B | F | [-0.42,1.48] | [-0.05,1.09] | [-0.05,0.98] | [0.38,0.62] |
| D | Doc. | 7B | N | [-0.63,1.31] | [-0.07,0.97] | [-0.06,0.88] | [0.30,0.72] |
| D | Train | 3B | F | [1.95,20.16] | [4.03,17.61] | [8.06,14.78] | [8.06,14.78] |
| D | Train | 3B | N | [0.34,17.61] | [1.88,14.05] | [4.97,11.76] | [4.97,11.76] |
| D | Train | 7B | F | [-1.61,7.66] | [0.47,5.44] | [1.41,5.04] | [1.41,5.04] |
| D | Train | 7B | N | [-1.55,7.19] | [0.54,5.44] | [1.68,4.91] | [1.68,4.91] |
| L | Photo | 3B | F | [-1.19,10.94] | [1.10,8.92] | [5.15,8.27] | [5.15,8.27] |
| L | Photo | 3B | N | [-1.84,10.39] | [0.18,8.64] | [4.23,7.72] | [4.23,7.72] |
| L | Photo | 7B | F | [-1.19,6.25] | [0.64,4.87] | [1.10,4.14] | [1.10,4.14] |
| L | Photo | 7B | N | [-0.83,5.61] | [0.92,3.86] | [1.19,3.22] | [1.19,3.22] |
| L | Test | 3B | F | [-0.35,21.53] | [4.51,20.14] | [9.03,16.32] | [9.03,16.32] |
| L | Test | 3B | N | [0.00,19.44] | [3.82,17.36] | [6.94,14.93] | [6.94,14.93] |
| L | Test | 7B | F | [-2.43,5.90] | [0.00,4.51] | [0.00,3.47] | [0.00,3.47] |
| L | Test | 7B | N | [-2.08,5.90] | [-0.35,3.82] | [-0.35,2.78] | [-0.35,2.78] |
| L | Doc. | 3B | F | [-0.98,1.15] | [-0.72,0.16] | [-0.72,0.16] | [-0.72,0.16] |
| L | Doc. | 3B | N | [-1.42,1.29] | [-0.78,0.39] | [-0.78,0.33] | [-0.78,0.33] |
| L | Doc. | 7B | F | [-0.31,1.30] | [0.19,0.83] | [0.19,0.83] | [0.19,0.83] |
| L | Doc. | 7B | N | [-0.66,1.36] | [0.15,0.83] | [0.15,0.83] | [0.15,0.83] |
| L | Train | 3B | F | [1.68,18.28] | [3.76,15.99] | [7.86,13.98] | [7.86,13.98] |
| L | Train | 3B | N | [0.67,16.06] | [2.62,12.77] | [5.71,10.75] | [5.71,10.75] |
| L | Train | 7B | F | [-1.95,8.00] | [0.13,5.85] | [1.21,5.24] | [1.21,5.24] |
| L | Train | 7B | N | [-2.08,7.66] | [0.27,5.91] | [0.94,5.38] | [0.94,5.38] |


## credit-turnover

**Which questions supplied the shift on two-page MP-DocVQA?** Each row uses 834 question records in 173 components. D and L use ANLS and string matching. F and N use fixed and native totals. Low and High improve only at that width. Apart improves at both widths over disjoint intervals. Meet improves at both with positive overlap. Counts are unweighted. The next four columns split $E$ in points. Once adds Low and High. Twice adds Apart, Meet and $S$. The two pairs of totals each sum to $\Delta H$ before rounding.

| Gr. | Size | Path | Questions / Low | Questions / High | Questions / Apart | Questions / Meet | Contributions to E / Low | Contributions to E / High | Contributions to E / Apart | Contributions to E / Meet | By threshold / S | By threshold / E | By question / Once | By question / Twice | Δ H |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| D | 3B | F | 221 | 94 | 9 | 19 | 12.17 | -4.88 | 0.31 | 0.20 | 0.42 | 7.81 | 7.30 | 0.93 | 8.23 |
| D | 3B | N | 219 | 94 | 7 | 21 | 12.37 | -4.84 | 0.21 | 0.20 | 0.23 | 7.93 | 7.53 | 0.64 | 8.17 |
| D | 7B | F | 225 | 95 | 13 | 19 | 13.85 | -5.55 | 0.11 | 0.35 | 0.58 | 8.76 | 8.30 | 1.04 | 9.34 |
| D | 7B | N | 225 | 101 | 13 | 13 | 13.00 | -5.87 | 0.32 | 0.01 | 0.65 | 7.47 | 7.13 | 0.98 | 8.11 |
| L | 3B | F | 114 | 86 | 0 | 10 | 9.42 | -5.77 | 0.00 | 0.00 | -0.16 | 3.65 | 3.65 | -0.16 | 3.49 |
| L | 3B | N | 111 | 83 | 0 | 13 | 10.41 | -5.69 | 0.00 | 0.00 | -0.22 | 4.72 | 4.72 | -0.22 | 4.50 |
| L | 7B | F | 136 | 98 | 0 | 7 | 13.70 | -8.74 | 0.00 | 0.00 | 0.67 | 4.96 | 4.96 | 0.67 | 5.63 |
| L | 7B | N | 140 | 98 | 0 | 7 | 13.18 | -8.74 | 0.00 | 0.00 | 0.73 | 4.44 | 4.44 | 0.73 | 5.17 |
