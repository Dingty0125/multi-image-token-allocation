"""Public visual document sources. Validate pinned files before decoding any PDF."""
from collections import defaultdict
from pathlib import Path
from hashlib import sha1,sha256
import ast,json,argparse,os
from time import sleep
from urllib.parse import quote
from concurrent.futures import ThreadPoolExecutor

DATASET='yubo2333/MMLongBench-Doc'
REV='2ff6aa9237fc777b6627dc57a486e9225ac5fb86'
TABLE=('data/train-00000-of-00001.parquet',82073,'11bf6119d28a4abfc72fd1569326e47c732ab807','bcdac3c96669634c34184814cede4fe57cf7ac0f98dde0e85936394f6a56a02d')
MIRROR='https://hf-mirror.com'
FILES=[["05-03-18-political-release.pdf",2531046,"16e6cee5cf2dc48a09f652ac290bee5897b222de","a1d9fc716060605412a10127c4e158febc9e2ae13af04cbcf88bcc789c474d49"],
       ["0b85477387a9d0cc33fca0f4becaa0e5.pdf",6789900,"512e382af85778f3eacf7017ac0fd1f716c4c182","004b6c63f504f3868b678e04339be94361434e405ff2cf54fbf84e894a71183c"],
       ["0e94b4197b10096b1f4c699701570fbf.pdf",1336503,"f7134e8a8578cd1b69f1a780f4346ced2c3c1f3b","13ff22623b747d1facbb405369001c6d3793322b24a56365bb8cef89db2f903e"],
       ["11-21-16-Updated-Post-Election-Release.pdf",5924004,"52ea44dd900bf0ca0b2843d9758ae0da12e13d38","8f49f93f1665fd5ff604e66ffed9649d8b18ce7f114ab43463aeac46cd3d00cb"],
       ["12-15-15-ISIS-and-terrorism-release-final.pdf",1652256,"e0e6910574aa26f82716419f8d7214e7abe03f0e","67a67fe7666cc3ffdf8517220eed96b1f6b180b25bea2f2761f9d957d460a619"],
       ["2005.12872v3.pdf",7634041,"d10e9c5960ee026dc77b7aa19547be86eb54b8c2","d4b846bd44896e1d21527f48eddc422c263c9a4f8a3fa4be249750956882698d"],
       ["2021-Apple-Catalog.pdf",5284032,"5b7cd2687428793c53d94b54ca711ac2e604ea8f","6ec3f43d9efb3df34e3ee3f0f72c2a3497892bdaf960fc0e6ce6a507bbc08425"],
       ["2023.acl-long.386.pdf",712862,"efc9dfb0a7b6435e66784c50c8246d54a8584ec3",None],
       ["2023.findings-emnlp.248.pdf",768651,"8678b427244ee3bad4f9cb495f82ff13ef3b118c",None],
       ["2024.ug.eprospectus.pdf",3379283,"c24664c492b52b88767f6c94437798f1600b5fef","c99d936c7f64f74a7d62b99120eae3c005e0f3dc69d67a07569cc1730570cadc"],
       ["2210.02442v1.pdf",4697845,"eed301a2d50e5a79512822aa0dbff9d775ac6b1e","d21971c4900736af848def300a03954f54a5827c3d14dfef77b5abcd0819555d"],
       ["2303.05039v2.pdf",1731233,"4d94d3eb721fd2a777d041db897acc5f8d280510","d12d658bde0b32460f392b15b75a5b3fa18b0d2528884909de1de34760cd84bc"],
       ["2303.08559v2.pdf",1473753,"8f474b4d5f990a14f23609c49246d7f5cb116fc9","14cbe24bdb2c54bc82811e9a0984780032ecbfd27a9b9871fb8e12921dcd159d"],
       ["2305.13186v3.pdf",2418832,"ef089b2c56935a676cf0ce3eedfd1399533c19f7","84d0c4afccf1b776b7a3c752c9f4b18580d199ccdbadc67a27f1fc02e9ea77ac"],
       ["2305.14160v4.pdf",6338813,"a220687cf572bf637cbe145730b03515cfd4a556","035b1659c5305a0c8157594cf41446fe72ade8d48efa99eb036dfa522d3431c4"],
       ["2306.05425v1.pdf",9805311,"37dba4414a849608eb2e48818f1cd2fcd91beea2","570cc7bda7a340972d3d74f30de647039f3edca3fce42f992bca5ca7bf894579"],
       ["2307.09288v2.pdf",13661300,"ec3d100ec656567e7cc37d355e53580797a6262e","1df284ce95f783002074bfe8f21d47c646b396ceb1736ea3ec0ea212fc070d91"],
       ["2309.17421v2.pdf",45669728,"aec2c158c5b70910348d5ab85c97d20b275ad650","0789456681582c1bf7bbb3e03c47c022476d4bb723cfe840ed8a183fb67ef198"],
       ["2310.05634v2.pdf",1847937,"2a61007a8b22abe04dc21e39bb3c4211cdc78eb6","7cb9c5f18f753325319d7cacf5d5a53d39ce1cf368c28fc85455388955cf0dfe"],
       ["2310.07609v1.pdf",1607888,"165402685eae67e50efe5c8bfebea7f793f631e7","d42888b4f18c3838dddf1d72e977fb500fea77354246b2f8d1c0a62f92b46bd2"],
       ["2310.09158v1.pdf",2762223,"df4a17d866c20033088f0881af55ab82e72b37ce","45e8a907fb0c10450be68cd1711548df85f806d66a8bfea9eb7adf51f4a3e227"],
       ["2311.16502v3.pdf",16763496,"ebf6dd0243db8ec8298c94786f75c5165669d936","48d87afcb1770e273491f946193f339c3e86ae85b46064e6e322ec732d42f2d1"],
       ["2312.04350v3.pdf",1205850,"0aed6b8d39eea88f6043034a053ec62258416530","6020ba90c4f16fb632cae4f698e565b25f713a58f13ebbdbd330ca5943b2fc24"],
       ["2312.09390v1.pdf",2299371,"9e853d9c30eb823cc40b992ce398ebb0849e88d8","720656b49d4c00dac26d6ebe10dad0d8482d3bcc87640a66b73867730b89515f"],
       ["2312.10997v5.pdf",1662567,"de08bb4facf08e3a9bcb2192df8aa1d82aefb196","396a0fadeb4cd40f5c8ccc36b73a0815f6cb4d7f6bfa53b6c48c1f9aba7c7e02"],
       ["2401.18059v1.pdf",2547113,"27e269b44c6aedfd54b6dca86a32afe40067a932","01319e2e6e6ecfd504ee1bbda41d023f9e060bd3505ab3c161baa1d6d696cf75"],
       ["2405.09818v1.pdf",25242519,"345ebd5b6f3568c849101400a3464696004370aa","60cc0caec7637ebd490e927f861500a9e191582f5babf1686d08ac454201ab6c"],
       ["3276a5b991c49cf5f9a4af0f7d6fce67.pdf",1004229,"ecafb58a4e08395a408cc64599f3b750d935991d","03708bc596d91f8d0000bc44b0794b1300fffa24ab96419e361e483d0d47be93"],
       ["379f44022bb27aa53efd5d322c7b57bf.pdf",287691,"9092b201e6aacb985525288d86be6e061da4b932",None],
       ["3M_2018_10K.pdf",1252586,"45ddf9a8f3cb8e2097b115be30392a120ff950e3","faf10c53fc6f1a8aa346ec3db79145e3ae6fbb3753c8064924e174d0a973934d"],
       ["52b3137455e7ca4df65021a200aef724.pdf",12263327,"09620a0d01b76f50776a02d2de202c7c8a37b061","b59a69ee9d61996ffb62e8c3db5f8ad41934c803f827f11d6b7da50f7e5026c4"],
       ["698bba535087fa9a7f9009e172a7f763.pdf",455160,"9e5abf8dcdcb7d04f4d08621a6aff623c484fa10",None],
       ["7c3f6204b3241f142f0f8eb8e1fefe7a.pdf",449018,"fe7db37fbd7015cf7d0322f6493609a4aee572e4",None],
       ["8dfc21ec151fb9d3578fc32d5c4e5df9.pdf",2371555,"e6ee0ea3f973bb0fb2d7b091426278ea27b53a1b","b38932583846e5de2daadcf65376621de643541ad2ec54f37ec205e4ebfc8b80"],
       ["8e7c4cb542ad160f80fb3d795ada35d8.pdf",3094711,"fbcb3ca1c5d10ba3966f1f9be0ae39a0a863df07","b5c5a7769d5fbcaf0ffc5bd7d67df17ce0c6c92dcadfa60cf34fff6d2c9161b0"],
       ["91521110100M_4K_UHD_Display_User_Manual_V1.1.pdf",1677202,"bbf14a22adda4143be0d21601710563f21266326","a3dfbac95e5c99ea9aa9fb830bd5f338d3278c7df28a775bc314acedc22b20d5"],
       ["936c0e2c2e6c8e0c07c51bfaf7fd0a83.pdf",308854,"2cc003abf90b53bc5ef4cfb9ae47b6c5f975c7a8",None],
       ["ACTIVISIONBLIZZARD_2019_10K.pdf",1274941,"8ba758c908bbdd143a7a8edb8911714062939fdd","017f1bbc1e37f2945a41fa2b5cf39d822e1e9d435a2c2b9c6b1cc76cd114a2df"],
       ["ADOBE_2015_10K.pdf",1457725,"5edc38896d51e63e0c076f23c11564313bef7cbd","f9ddba652f19e20752d98b1b4cedcebcb1a9a6d11dd23ab2e2f00f009a164c24"],
       ["AMAZON_2017_10K.pdf",627047,"590ff1725b8f51a3809157db039da074c912b6c8",None],
       ["BESTBUY_2023_10K.pdf",703034,"bf024d862a895af1fb75bdb632fa31aa04d746ad",None],
       ["BRO-GL-MMONEY.pdf",4415868,"ffd41383dbe1dbe36c2eda885f2fd22c38857e13","5967410aa6e7e69f0b8dfbcf1dcd15e4ffda0a7f4b87b406c48d73755a19cfeb"],
       ["Bergen-Brochure-en-2022-23.pdf",11939314,"b8d3c42ce517c6a6ee6324261420daa33aa5ce91","f1c950b0504468709292128095a0f7b503b8f4107a42e1258cda7bc01192de7d"],
       ["COSTCO_2021_10K.pdf",765319,"8969f7a2601c92a9a1a65fcd137b94a868074e29",None],
       ["Campaign_038_Introducing_AC_Whitepaper_v5e.pdf",3813435,"cf85d09cd8081a0e844cfd80c9b47e0a77b1343e","185095809183fcc58ed8dee7eac4da1011e042639ffa1bf1bdd817ed5049e4a0"],
       ["DSA-278777.pdf",771368,"34e19adceb7580fd37f571532f51221615e2b192",None],
       ["GPL-Graduate-Studies-Professional-Learning-Brochure-Jul-2021.pdf",1256526,"4a32b75bf4b6dcbf5a8d4f4d9a07006b5dff36f9","83424ce04cc38c567e121a1f6827e370a878917a8d8b5b7743e05f1c49042f5b"],
       ["Guide-for-international-students-web.pdf",8266993,"4373015f9fb5b7a5c0a478309e397c2c2d893027","19be7df5dce477f643b627e6ecb61f400acda0f9e7394a50b7a7a0730d0fbd2f"],
       ["ISEP_student_handbook_2020.pdf",1432092,"cc3ff3eda5363138c566af4d42011a00666652da","27163e80a71d12f267592d87c1112413ac85ed432c766f45e9558a47e6f9cb80"],
       ["Independents-Report.pdf",741327,"042a7d49f6124d571e03e6ded02059508cc5517d",None],
       ["Macbook_air.pdf",3871985,"358f599f5bfe604b955ac21055faa376b360b3da","d99de99131b4d8a5471d3e3d96befaa1e6152560d12a93f854c5dd95e54225aa"],
       ["NETFLIX_2015_10K.pdf",578489,"760e1d5c344c3fe31c14ac367a4a8789f239b5b0",None],
       ["NIKE_2021_10K.pdf",877882,"63761b6954735b2d057424e8a056c82bb58ffdb7",None],
       ["NUS-Business-School-BBA-Brochure-2024.pdf",3958495,"56523cc6abc04d006817cb44e85d68013620d0f2","482a559e9e2cae5a831c11565786ac274d67e0f5b1096927e7fdf1c25152358e"],
       ["NUS-FASS-Graduate-Guidebook-2021-small.pdf",15118768,"8b89457719d2ade67b057bd98db3199e09cc4b7d","8e7802bfbb70e4126bcc6a5f4d06bcc1c549dd24cf4c90a143eab8971abe66a8"],
       ["NYU_graduate.pdf",31841340,"008c91b25649715a4a507148129c05eb97176ba1","16ee1cfbd58f9c6a3793c66ff5f4ec38dd864ac9fd7a9b7186f8af7db53f870b"],
       ["PG_20.07.30_U.S.-Views-China_final.pdf",2620223,"3fc4e8c5102e938beb3eb47c17c93eb1ddd8e1ca","a529a14b12bfa3986b6b86c5ad26622f50e688332c03d4670ec9fe1b7076eb10"],
       ["PG_2020.03.09_US-Germany_FINAL.pdf",658530,"d34125ab8ed4690c327774762c2c9fd7fc846b05",None],
       ["PG_2020.05.21_International-Cooperation-COVID_FINAL.pdf",3297241,"925c560fe1f63cb4f9d6dee1743ae23a3d01e4e5","7b4ecd097f7fcb980c8cdcc1771915bcd0ff548de2de02194769d1c8c39d163c"],
       ["PG_2021.03.04_US-Views-on-China_FINAL.pdf",2734242,"10b2470e5cda4f1d5e8744f1a1511803e3fe1da2","a1d2be648c1752c4ec86c398ae3e199fd0976a61c4fcd4060a5497750425b461"],
       ["PH_2016.06.08_Economy-Final.pdf",2848610,"40d6de1d883438912a6c142aad807b8e350a4ecc","10e57152f44d1a2b2d5325c4aafec4970b573b672ab253fb233731f327e7856c"],
       ["PIP_Seniors-and-Tech-Use_040314.pdf",525251,"252652a4391fd7b439e7df9c0c519eedd4efda95",None],
       ["PI_2017.10.04_Automation_FINAL.pdf",9370404,"7c8233a4f3910cfbe2563d1a2c87a4d6ace00f71","9c60be28b53db3b25cb758c7c50285f1ce475f94f926b77e53f59633f26c589c"],
       ["PI_2018.11.19_algorithms_FINAL.pdf",5395179,"371b3b14f3af54a58f4bb011a7d1dda4ff986ee9","4f8f9048760c3ef36fd08737cdf925628b6401a38164655571ac7ac1ce5f2450"],
       ["PP_2019.01.17_Trump-economy_FINAL2.pdf",4184545,"5a375bd729c47e8b6b5fdacebe63793da1118b52","35450aabe044f8af225c0ef26cb770a4e36e87623ed1185aed25853bc3ba90bb"],
       ["PP_2020.08.06_COVID-19-Restrictions_FINAL-1.pdf",3362691,"043e8124fdc021f7f90423cb392584b65e92e061","db945aff713c1b81938db35a35cb27e3630c31c9f0a5c77d435df2d82e2d6ecf"],
       ["PP_2021.04.22_voting-access_REPORT.pdf",3180371,"b7e9a7ee5bca2e1cba83a20bdc23953f99f4a02f","192f585da0105856e0b56f286049fa5a23ae36b81bf54ae87ed2bb08b6f9778f"],
       ["PRE_2022.09.29_NSL-politics_REPORT.pdf",13419451,"ae9076cc9b39f368056781029b3f2bcbb0ea979f","e04912074ec706c890bae376722b87b6cb626b2b53b33d43bc029d5a17ac7601"],
       ["PS_2018.01.09_STEM_FINAL.pdf",14287689,"d4b8a337d997e7e4e5e28511c0891f13a421d543","6fff1e95a1b944a416a0b4e5d9d4112b9716106cfdd16c3b2b21d9bca8b6bafa"],
       ["PWC_opportunity_of_lifetime.pdf",3751809,"aec610b49765e63f020d17f9fc7ca87361bbc092","ba92752271eac6db634d84d9ae29840f08e252b71a7e2ab0dc068e9e91a4ba4b"],
       ["Pew-Research-Center_Hispanic-Identity-Report_12.20.2017.pdf",4079034,"45587688b2e615654a29ebfdf4745a8fb9e12e82","29502cf5dbeeed56204d62786c9a6e8c55579d72bce57b84d370c9fff503d164"],
       ["RAR.pdf",5453220,"8c0cfe25c47395f78757036206100210a384d5d9","154b7ddf558e01be8b11ded9aec5645b5a8db1052877e2c0aa6909cf9596377c"],
       ["SAO-StudentSupport_Guidebook-Content.pdf",8813581,"5851d090024124bc4103f52f233b753ad703d5e6","7515cd264f0a33a782169d938a291e9ec4fc81a094a30a4ecf951d4cfa7ff336"],
       ["STEPBACK.pdf",1024673,"618b2961809711131523e6f94d753007b7fe7078","1068e568b292ce57a6e980eab659fd084eb8a3c03bcedb2164cafc35337b5ad2"],
       ["Sinopolis-Chengdu.pdf",19410173,"abb3cb7c487d972e8d1f42c073e3397f9527fbde","850436eff14422e68332c66ad72c58232afe8983ce15dfb04a848a742ca4f0db"],
       ["SnapNTell.pdf",17391142,"f0fca2cea056c234a8133c50917be50f0bf13e4e","595241adee0bb0612dc89c287240b8c8b59d1c7f15fe6c15b04e7e43d722a1b9"],
       ["StudentSupport_Guidebook.pdf",8813581,"5851d090024124bc4103f52f233b753ad703d5e6","7515cd264f0a33a782169d938a291e9ec4fc81a094a30a4ecf951d4cfa7ff336"],
       ["User_Manual_1500S_Classic_EN.pdf",1789965,"117fb2734b11d927df9ff6b7bda981c3ad788f0b","ba6a07e262b070f963cf1f4ef3372074d08e5820a833f130e67d597af211359c"],
       ["a4f3ced0696009fec3179f493e4f28c4.pdf",100113,"e9b6c383c09a23bfd505ac4b9f54eaf178376f2c",None],
       ["a5879805d70c854ea4361e43a84e3bb2.pdf",377310,"74c137653818fe88b1ff4a94f1d1c34032c1f546",None],
       ["afe620b9beac86c1027b96d31d396407.pdf",522738,"56a5bef07fc2d8fb8b5b2a33c5b8fe9e0ffe90d3",None],
       ["amb-siteaudits-ds15-150204174043-conversion-gate01_95.pdf",2929623,"0e0fd5eb411e5d2a5b08ad90d6008208b2cd230d","181c9f34668397c8ff0e5e0ca7ceed59f2ec023a7fb51ee204983a57e2af779c"],
       ["asdaaburson-marstellerarabyouthsurvey2014-140407100615-phpapp01_95.pdf",4472720,"e43e96b20ca052bff623ed55bfd78e367b48678f","737e16a1aaac8ba108e7dc92d542960b93c07fe723593920b528557394e4986b"],
       ["avalaunchpresentationsthatkickasteriskv3copy-150318114804-conversion-gate01_95.pdf",1960940,"63c10425d3b1d76f82c0aaaf41d1a5b111607ac7","40e8219add5c83ebe97ce47a3a8e4bce3dd1c27ecc592f897dba0f3a4a6ec831"],
       ["b3m5kaeqm2w8n4bwcesw-140602121350-phpapp02_95.pdf",1906963,"64caace24a4eb53fbc9ceeff827f124e15a02780","43be9592854c7da10bf011335faec017b726ff2e23bb4ccae7e8fe88d7801f22"],
       ["bariumswallowpresentation-090810084400-phpapp01_95.pdf",7498433,"a7a632c8e75f57ba7bcba33f9d2079a2cf7431dc","8fc1f4121b4fa69f2f87b37a6236bc40578b0a93e5c94fa886cfef751e0f11b6"],
       ["bdf54dxa.pdf",7669178,"fed5c0655427a80f6ec283ba79c2d1442dadc735","d012fa4f6b35eab5507789709b08101d05c0993cc43ac9495165ef896620018b"],
       ["bigdatatrends-120723191058-phpapp02_95.pdf",2891511,"3fc823a1679304ffb37fc8e668d3332385080b63","8cbcce574c75ffb1e78905910616493ad88242e98047aa93ec648a798a64ece3"],
       ["c31e6580d0175ab3f9d99d1ff0bfa000.pdf",2814575,"d1de1a0ee41d58ceee269ca5ae01d32d721f8130","972056ce39de67fc3eef402099a8f58fa3388a5142b4314a286968e7999bbc74"],
       ["caltraincapacitymountainview1-150701205750-lva1-app6891_95.pdf",2238680,"8308697b315d0a7a7396a1bf2c7519f36bd05dbb","ebe07324dff37acdb4f322bcea916736ce911a4b9e0678099a4e4a0ce2e0f418"],
       ["camry_ebrochure.pdf",3601732,"6628f53f6081299180ed8bdbc68245d3bd1d4c71","d3f8049bc0c48b735b7c4e0d6399ed9e8188afd332f58829f44e1c39cfb13528"],
       ["catvsdogdlpycon15se-150512122612-lva1-app6891_95.pdf",5296218,"0aa0be920f47074a5d3bc0689219d298c184b3d5","40a74d3fc5e73c81465206a4043c19b850daf66fc5617756f5894d25ad054b4b"],
       ["chapter8-geneticscompatibilitymode-141214140247-conversion-gate02_95.pdf",5549617,"4e00084429768d2e09e1a6622a819274ed1196ba","c4955415e7229ad3460f572dc7a4eac9c82ccdab0156cf22069f52046e5cb914"],
       ["competitiveoutcomes-091006065143-phpapp01_95.pdf",5231491,"7eee35e6c0279ac07386f52cd39db8873b509c38","964fc4748a7698dd5af398a714f97cf430ff93f8646b75021c43bfb392fae870"],
       ["csewt7zsecmmbzjufbyx-signature-24d91a254426c21c3079384270e1f138dc43a271cfe15d6d520d68205855b2a3-poli-150306115347-conversion-gate01_95.pdf",3658047,"af0bab8d6b7d8555bad3dc0b85b4d92441267297","68edff324f440da6f72a5372bc622f0f81ae3a243b921c6798912402368303df"],
       ["ddoseattle-150627210357-lva1-app6891_95.pdf",2948693,"7c58155e78e13a113d09d8cf7099d93cc145fbc2","2495123a46df51c4c552350d7bdaefc5a3f0dfb5f16d5b741b65b9bd7126f547"],
       ["digitalmeasurementframework22feb2011v6novideo-110221233835-phpapp01_95.pdf",15398470,"ffce3c66ba49f0fb4247cae577dbeafd3e6193e6","13562992665a0bcb5b7ae43f633c32005b03a78f189db00890cefdd4db862ba8"],
       ["disciplined-agile-business-analysis-160218012713_95.pdf",2712146,"d26aed48613544dba032e0e0cb35feba7a0bbd6a","1d2c0cb82cb55ae00a8121bc6fa476cb16057bd7c291cdd34323852ba125736c"],
       ["dr-vorapptchapter1emissionsources-121120210508-phpapp02_95.pdf",11191551,"3dfdd0ed3d3de668d39e6ca95929193e5831160b","13562992665a0bcb5b7ae43f633c32005b03a78f189db00890cefdd4db862ba8"],
       ["e639029d16094ea71d964e2fb953952b.pdf",774511,"209f06ce3f5e486d8fd5b35803905b6c30de9eeb",None],
       ["e79deb02a0c0e87511080836c5d4347b.pdf",475553,"2bf6e75c4e269bdbe11d0e37dcbe3b907c4db9a3",None],
       ["earlybird-110722143746-phpapp02_95.pdf",4037538,"1b93a822b6811e72bd1527ad229b251bc11353ef","5d2e813c9f5ff982ed03b16f925fa9b493e788941dbeb2569d83d82e40f9d904"],
       ["earthlinkweb-150213112111-conversion-gate02_95.pdf",2943084,"93e0992cb1211e70a7ab0a2ca90d850fdbb5cea1","9548d570d5a26812882f7e4a9d022b00dd993fe9f11479d540a189b85ac93d75"],
       ["ecommerceopportunityindia-141124010546-conversion-gate01_95.pdf",1790232,"40dff071ffc17dcb28eaebaf46988c74ff6a783a","711e018acdc5c26fb0847bf98296d4f3935080d72bc959d7104a183ee376618f"],
       ["edb88a99670417f64a6b719646aed326.pdf",9088735,"ffa8aba6c2330280a0c2ea130e941b75f5ed302a","c7ff0cf6af8e08ec6075f7bae1c4272e170058ac308bb43faa64194a38c6369f"],
       ["efd88e41c5f2606c57929cac6c1c0605.pdf",1291838,"ceedbb8fc10a36c1dfaf8212a9d81b2f26a5399f","6c5b29bf0cba703de3ce7baa19aaf61771596e906d388cee5fb40a1bda740d18"],
       ["efis-140411041451-phpapp01_95.pdf",2783434,"56072e350336fcc8a053a5b777a853f6b41131ff","fedeac3e243be354fc875321e5f168441f2032e88ccadb9875267cb7cf7d67d6"],
       ["f1f5242528411b262be447e61e2eb10f.pdf",3660938,"a9347d4ba25afa638a1eed330a5a1968037d1edb","120054270633261077812b834bf62fe3d60d812adcd750c9f082e71a12725622"],
       ["f86d073b0d735ac873a65d906ba82758.pdf",272719,"eb6b1ee09467bc9d1cf4a8dc2e3446f23815bff7",None],
       ["f8d3a162ab9507e021d83dd109118b60.pdf",221641,"3e2f213eb65d0eecdf6f6182cabe803a4fedf5a9",None],
       ["fd76bbefe469561966e5387aa709c482.pdf",1586692,"dab01e293988d9259067fc544d813e5aa4a1fb2b","3fc1c32fe534bc49d025c8699be4421a2abba60c71bdc360121c1f974e36a819"],
       ["fdac8d1e9ef56519371df7e6532df27d.pdf",1295962,"c7054e54bbc89582f19705d960df4a98f3f72578","df65695cae4e30afe465edf187d334d55fa9a2c0ac7d72269cef09b38d2d39f1"],
       ["finalmediafindingspdf-141228031149-conversion-gate02_95.pdf",3021284,"9f5bf0de2605f531f176d345dd1521be7c008652","e63ef520ce513cb19132f57d6efe8a59cf180a5a2aee4bbff1c4718804b06caa"],
       ["finalpresentationdeck-whatwhyhowofcertificationsocial-160324220748_95.pdf",1702874,"70473e519963829332033a7eea1764246fbe9c1a","68e5cabd0df9afe788abadb337e5666e9dbfd458a777d25df370d3ff4a52a863"],
       ["formwork-150318073913-conversion-gate01_95.pdf",4985671,"9cc017cc35c87468fef8d0527677c6fc7a4385ad","7eefebebdb9c5b0f6ba96e7e0e493123e58955ad60f380e0f2bbe3c7427ab366"],
       ["germanwingsdigitalcrisisanalysis-150403064828-conversion-gate01_95.pdf",1464468,"90647cb638d4c4d158d72c1e23695d2a43be60aa","9304adb2d85ad6065e05f832a6f315ea4f74bb4c30080fd103a0a0e014ae7111"],
       ["guojixueshengshenghuozhinanyingwen9.1.pdf",19651858,"d011766ca40f9f3031d5ec4b124f1571b14e0096","b82471e5adf0c53bfeebddedf382cf81ee4ee2e3d8f4b21829adf525e7374463"],
       ["honor_watch_gs_pro.pdf",724735,"589a92e253a364b4da25ddd5d4ca626829bd7f9c",None],
       ["indonesiamobilemarketresearch-ag-150106055934-conversion-gate02_95.pdf",3342422,"e6a33b8bf3158d4393535f5da86678de022540f8","a0635f60d506ec1acaed5f331de89dec23e47c2184fd8f52e802def3540a81be"],
       ["measuringsuccessonfacebooktwitterlinkedin-160317142140_95.pdf",1610338,"44639c272c08e6275633b4cb1c551eb74e6c9b70","8d5e3496c76816158c84abc2155284bae16f713c7501bf8da10e58a2bf871374"],
       ["mi_phone.pdf",24877442,"cb1186685f47414fc08e39dbe0b61d26680e50b6","c5feec13dc1033920affd4fb6dff558d265f917fd19aaa21fe39ce15b31a1712"],
       ["mmdetection-readthedocs-io-en-v2.18.0.pdf",1539783,"aac4a8c85622d2f334e4403893889ccaec754762","8d7fccbf5690ad72fadcffda6f4a7aa808a79853398addf89f765e5f34ab8d9b"],
       ["nielsen2015musicbizpresentation-final-150526143534-lva1-app6891_95.pdf",2805732,"ce7b69a19f192aaab70b61a1aab5e58caf227123","10adef9ab39eba5eb3679669e323145147d121892b1d3efd65407be301b40c97"],
       ["nova_y70.pdf",4112562,"7d282942e82932c423be2d0d6c726140315a865c","1d645b8b4b035ca54e197309d3d0db23e89cfc406066f030db44ee2cd0e536a5"],
       ["obs-productdesc-en.pdf",1146273,"5cff1fe48a23defef55489953039279490818e71","67356c31d3733fc786b769a585ee7a2e8aae4e98b0dc113e8511d45832c099e9"],
       ["owners-manual-2170416.pdf",1572727,"b66ffd745a773219d97db669f30082b14ff148cf","91e70aaf49192b4deb640154a50d0b14976c831be11a7f858f9e953a761b8681"],
       ["q1-2023-bilibili-inc-investor-presentation.pdf",4266409,"4f774da3902c8cb23df38b1284c9942a6ecb48d5","6371f5760d51eef3ff66d6c4217ed8d3613e30cc59800c262511bc641db8d8c5"],
       ["reportq32015-151009093138-lva1-app6891_95.pdf",1618840,"dddda3dd7d52e3cd96bc2a5a1e15566b441d71c7","2c9691d3a9dcd6bf400d3b20d2fc7a24bdf01bf0195b6e1ac602997847e2d021"],
       ["san-francisco-11-contents.pdf",2028300,"2339cfdaa26855c3bf1ad29433c84aa87249544a","e538e1e713684742ce5d6686efefc8e5c182e6f62f1a79f59ed0b2f0bc1e7e80"],
       ["stereo_headset.pdf",2730573,"985599735e5730579b199bdbb5a02b03e44393e2","d17cde8229847cb53926e578d70410cf46f9dbfb8a0d62cf675e18c3625507e3"],
       ["t480_ug_en.pdf",8817249,"a4d3c9f3bde19ea1a0cc23b6642991126b598d26","ee0393dadb951a955032b56dc4ac1a0b34a1ad425814b9f301c1b8f483b5f675"],
       ["tacl_a_00660.pdf",1109602,"277fa2e26e6e2abf7ee46b2ee3a3886b1667f47d","40b3ef43cd3a003e5f9ed00426ee681d6d83cfa9c4a175f676d80b8fafd8c0cf"],
       ["transform-software-delivery-with-valueedge-brochure.pdf",8338928,"703eebf6e3db286ff441b94877bf30ff1ebebe41","659e609bbae0bd631b18a1f20e58cbcaab083a4e99b5475797e95958308cdb85"],
       ["watch_d.pdf",389268,"14cb93479ef9103d7290fdf68d32e189c929e27b",None],
       ["welcome-to-nus.pdf",8048776,"4f805fd248d027df9ab45b16e417e2bc75419341","7dea5266e6c8eaa3e3549c6796dfab684cc7fa808e14386d6cf1e413479a61b3"]]
ISSUE=["2021-Apple-Catalog.pdf","2023.acl-long.386.pdf","2023.findings-emnlp.248.pdf","Campaign_038_Introducing_AC_Whitepaper_v5e.pdf","Guide-for-international-students-web.pdf","NUS-Business-School-BBA-Brochure-2024.pdf","NYU_graduate.pdf","PIP_Seniors-and-Tech-Use_040314.pdf","Sinopolis-Chengdu.pdf","amb-siteaudits-ds15-150204174043-conversion-gate01_95.pdf","digitalmeasurementframework22feb2011v6novideo-110221233835-phpapp01_95.pdf","dr-vorapptchapter1emissionsources-121120210508-phpapp02_95.pdf","efd88e41c5f2606c57929cac6c1c0605.pdf","fd76bbefe469561966e5387aa709c482.pdf","honor_watch_gs_pro.pdf","mi_phone.pdf","mmdetection-readthedocs-io-en-v2.18.0.pdf","nova_y70.pdf","obs-productdesc-en.pdf","san-francisco-11-contents.pdf","tacl_a_00660.pdf","watch_d.pdf"]
NAMES=[r[0] for r in FILES]
assert len(FILES)==len(set(NAMES))==135 and sorted(NAMES)==NAMES
assert set(ISSUE)<=set(NAMES) and len(ISSUE)==22
assert all(s==Path(s).name and s.endswith('.pdf') and 0<n<50000000 for s,n,_,_ in FILES)


def matches(raw,item):
    name,n,g,sha=item
    if len(raw)!=n:return False
    if sha:return sha256(raw).hexdigest()==sha
    return sha1(('blob '+str(n)+'\0').encode()+raw).hexdigest()==g


def take(root,item):
    name,n,oid,h=item
    return root/('annotations.parquet' if item==TABLE else 'doc-'+oid+'.pdf')


def confirmed(root,item):
    f=take(root,item)
    assert f.is_file() and not f.is_symlink() and f.stat().st_size==item[1]
    b=f.read_bytes()
    assert matches(b,item)
    return b


def obtain(root,item):
    import requests
    local=take(root,item)
    if local.exists():
        confirmed(root,item)
        return True
    obj=item[0] if item==TABLE else 'documents/'+item[0]
    s=requests.Session()
    s.trust_env=False
    attempts=[]
    for version,suffix in ((REV,''),(REV,'?download=true'),('main',''),('main','?download=true')):
        url=MIRROR+'/datasets/'+DATASET+'/resolve/'+version+'/'+quote(obj)+suffix
        try:
            with s.get(url,stream=True,timeout=(10,42)) as r:
                if r.status_code!=200 or not r.url.startswith('https://'):
                    attempts.append(str(r.status_code))
                    continue
                payload=bytearray()
                for part in r.iter_content(262144):
                    payload.extend(part)
                    if len(payload)>item[1]:break
                if not matches(payload,item):
                    attempts.append('hash')
                    continue
                with local.open('xb') as out:out.write(payload)
                confirmed(root,item)
                print('verified',local.stem,item[1],version[:8],flush=True)
                return True
        except requests.RequestException as e:
            attempts.append(type(e).__name__)
            sleep(1)
    print('unavailable',local.stem,attempts,flush=True)
    return False


def roster(root):
    import pyarrow as pa
    import pyarrow.parquet as pq
    b=confirmed(root,TABLE)
    rows=pq.ParquetFile(pa.BufferReader(b)).read(
        columns=['doc_id','question','evidence_pages'],use_threads=False).to_pylist()
    assert len(rows)==1091
    groups=defaultdict(lambda:defaultdict(list));flagged=set()
    for r in rows:
        i=NAMES.index(r['doc_id'])
        text=r['question']
        assert type(text) is str and text.strip() and '<|' not in text and '|>' not in text
        z=ast.literal_eval(r['evidence_pages'])
        assert type(z) is list and all(type(a) is int and a>=0 for a in z)
        if len(z)!=len(set(z)) or 0 in z:flagged.add(i)
        groups[i][text].append(sorted(set(z)))
    assert set(groups)==set(range(135)) and len(flagged)==5
    out=[]
    for i,y in sorted(groups.items()):
        questions=[]
        for q,ls in sorted(y.items()):
            if not all(len(x)==1 and x==ls[0] for x in ls):continue
            questions.append(dict(text=q,sha=sha256(q.encode()).hexdigest(),labels=[x[0] for x in ls]))
        out.append(dict(index=i,group=FILES[i][2],issue=NAMES[i] in ISSUE,
                        index_anomaly=i in flagged,questions=questions))
    active=[x for x in out if len(x['questions'])>1]
    q=[y['sha'] for x in active for y in x['questions']]
    assert len(active)==121 and len(q)==len(set(q))==475
    return out


def needed(root):
    tasks=roster(root)
    targets={r['group'] for r in tasks if len(r['questions'])>1}
    inventory={r['group']:FILES[r['index']] for r in tasks if len(r['questions'])>1}
    singles=[r for r in tasks if len(r['questions'])==1 and r['group'] not in targets]
    assert len(singles)==11 and len(targets)==120
    # Select the smallest two held-out files for staging tests, plus a third if a page overlaps.
    for r in sorted(singles,key=lambda t:(FILES[t['index']][1],t['index']))[:3]:
        inventory[r['group']]=FILES[r['index']]
    return list(inventory.values())


def run(root,workers):
    root.mkdir(exist_ok=True,parents=True)
    assert root.is_dir() and not root.is_symlink()
    assert obtain(root,TABLE)
    required=needed(root)
    with ThreadPoolExecutor(max_workers=workers) as executor:
        z=list(executor.map(lambda item:obtain(root,item),required))
    print('files',len(z),'valid',sum(z),'required bytes',sum(x[1] for x in required),flush=True)
    assert all(z)
    for item in required:confirmed(root,item)
    print('COMPLETE public-files',len(required),flush=True)


if __name__=='__main__':
    if not __debug__:raise RuntimeError('enable assertions')
    os.umask(0o077)
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,required=True)
    p.add_argument('--workers',type=int,choices=(1,2,3,4),default=3)
    opt=p.parse_args()
    run(opt.root,opt.workers)
