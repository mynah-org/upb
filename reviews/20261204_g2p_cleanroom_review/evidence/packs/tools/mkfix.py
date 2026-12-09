"""Write fixtures.tsv (word, expected IPA, rule group) for each pack. Expected IPA was written from the rule
specification and reviewed by hand; this helper only lays out the file (it asserts the engine agrees)."""
import sys
from g2p import g2p, ROOT
F = {
'zu': """ukuthi ukʼutʰi aspirated
phakathi pʰakʼatʰi ejective_vs_aspirated
kakhulu kʼakʰulu aspirated
pata pʼatʼa ejective
idolobha idɔlɔbʱa slack_bh
bala ɓala implosive
bhala bʱala slack_bh
umbhoshongo um̩bʱɔʃɔŋɡɔ syllabic_m+mbh
ambhishi ambʱiʃi mbh
uhambo uhambɔ mb
abantu aɓantu nasal_stop
inkampani iŋkampani velar_nasal+mp
zonke zɔŋkɛ velar_nasal
ngemva ŋɡɛmva ng
eziningi ɛziniŋɡi ng
ezintsha ɛzint͡ʃʼa tsh
cishe ǀiʃɛ click_dental+sh
ukuqonda ukʼuǃɔnda click_alveolar
uxolo uǁɔlɔ click_lateral
cha ǀʰa click_aspirated
isiqhingi isiǃʰiŋɡi click_aspirated
sokuxhasa sɔkʼuǁʰasa click_aspirated
yokugcina jɔkʼuᶢǀʱina click_slack
igqoka iᶢǃʱɔkʼa click_slack
gxuma ᶢǁʱuma click_slack
kancane kʼaᵑǀanɛ click_nasal
inqubo iᵑǃuɓɔ click_nasal
inxusa iᵑǁusa click_nasal
imingcele imiᵑǀʱɛlɛ click_nasal_slack
ingqondo iᵑǃʱɔndɔ click_nasal_slack
ingxenye iᵑǁʱɛɲɛ click_nasal_slack+ny
kahle kʼaɬɛ lateral_fric
ukudla ukʼuɮa lateral_fric
indlela indɮɛla ndl
izinhlobo izint͡ɬɔɓɔ nhl
hhayi ɦaji hh
amahhashi amaɦaʃi hh+sh
manje maɲd͡ʒɛ nj
jabula d͡ʒaɓula j
umthetho um̩tʰɛtʰɔ syllabic_m
umsebenzi um̩sɛɓɛnzi syllabic_m
umuntu umuntu no_syllabic_m
futhi futʰi f
umhlaba um̩ɬaɓa syllabic_m+hl
kanye kʼaɲɛ ny
""",
'yo': """àwọn a˩wɔ̃˧ nasal_vowel+mid_in_toned
wọ́n wɔ̃˥ nasal_vowel_high
ìbọn i˩bɔ̃˧ nasal_vowel
fún fũ˥ nasal_high
fun fũ untoned
ohun ohũ untoned_nasal
òfin o˩fĩ˧ nasal_in
ìyẹn i˩jɛ̃˧ nasal_en
ènìyàn e˩ni˩jã˩ nasal_low
inú i˧nu˥ onset_n
ninu ninu onset_n_untoned
ẹranko ɛɾãko nasal_before_C
gbogbo ɡ͡boɡ͡bo labial_velar
ìgbà i˩ɡ͡ba˩ labial_velar
pé k͡pe˥ labial_velar_p
ṣe ʃe sh
oṣù o˧ʃu˩ sh
ojú o˧ɟu˥ j
lórí lo˥ɾi˥ r
ẹ ɛ open_mid
ọmọ ɔmɔ open_mid
ọjọ́ ɔ˧ɟɔ˥ tone_on_dotted
ń n̩˥ syllabic_nasal
ńlá n̩˥la˥ syllabic_nasal
ǹkan ŋ̩˩kã˧ syllabic_velar
nǹkan n̩˧ŋ̩˩kã˧ syllabic_mid
nkan ŋ̩kã syllabic_untoned
àǹfàní a˩m̩˩fa˩ni˥ syllabic_labial
ḿbọ̀ m̩˥bɔ˩ syllabic_m
náà na˥a˩ long_by_two_vowels
láti la˥ti˧ high_mid
àti a˩ti˧ low_mid
tí ti˥ high
ti ti untoned
sì si˩ low
ilé i˧le˥ mid_high
ìlú i˩lu˥ low_high
yìí ji˩i˥ y
wípé wi˥k͡pe˥ w
bá ba˥ b
dé de˥ d
hàn hã˩ h+nasal_low
kò ko˩ k
mo mo m
""",
'ha': """'yan j̰an apostrophe_y
‘yan j̰an apostrophe_y_curly
ƴan j̰an hooked_y
taɓa taɓa implosive
ɓangaren ɓaŋɡaɽen implosive+velar_nasal
ɗaya ɗaja implosive
waɗanda waɗanda implosive
ƙasa kʼasa ejective
buƙatar bukʼataɽ ejective
tsarin t͡sʼaɽin ejective_affricate
matsayin mat͡sʼajin ejective_affricate
shi ʃi sh
cikin t͡ʃikin c
wajen wad͡ʒen j
akwai akʷai labialised
gwamnati ɡʷamnati labialised
ƙwayar kʼʷajaɽ labialised_ejective
kyau kʲau palatalised
gyara ɡʲaɽa palatalised
ƙyauren kʼʲauɽen palatalised_ejective
fyaɗe ɸʲaɗe palatalised_f
jama'a d͡ʒamaʔa glottal_stop
ma'ana maʔana glottal_stop
al'adu alʔadu glottal_stop
ruwa ɽuwa rhotic
kamar kamaɽ rhotic
tafiya taɸija f
amfani amɸani f
yankin jaŋkin velar_nasal
kungiyar kuŋɡijaɽ velar_nasal
wannan wanːan geminate
amma amːa geminate
yadda jadːa geminate
Allah alːah geminate
raayi ɽaːji written_long
daga daɡa unwritten_tone_length
dàgà da˩ɡa˩ written_low_tone
hausa hausa diphthong_unmarked
zuwa zuwa z
mutum mutum m
lokaci lokat͡ʃi c
dole dole d
bayan bajan y
""",
'lg': """abantu abaːntu implicit_long_NC
ekintu eciːntu implicit_long_NC+soft_k
ekyuma ecuːma implicit_long_Cy
omwana omwaːna implicit_long_Cw
kye ce final_short_Cy
bwe bwe final_short_Cw
ggwanga ɡːwaːŋɡa geminate+Cw+NC
eggwanga eɡːwaːŋɡa geminate
okugenda okuɡeːnda implicit_long_NC
ensimbi eːnsiːmbi NC_initial_vowel
enkola eːŋkola velar_nasal
nkola ŋkola initial_NC
bulungi buluːɲɟi palatal_nasal_soft_g
nga ŋɡa ng
ng'abantu ŋɡabaːntu elided_nga
ng'ate ŋɡate elided_nga
nng'oma ŋːoma geminate_velar_nasal
eŋŋoma eŋːoma geminate_velar_nasal
ŋaanya ŋaːɲa velar_nasal_letter
nnyo ɲːo nny
ennyanja eɲːaːɲɟa nny+nj
kumenya kumeɲa ny
kino cino soft_k
gya ɟa gy
gyabwe ɟaːbwe gy+long
bbiri bːiɾi geminate+r
kkumi kːumi geminate
kyokka cokːa geminate_short
emmere emːeɾe geminate_m
abaana abaːna written_long
okubeera okubeːɾa written_long+r
kkooti kːoːti written_long
mbeera mbeːɾa mb
uganda uɡaːnda nd
nsonga nsoːŋɡa ns
njagala ɲɟaɡala nj
era eɾa r
eri eɾi r
olugero oluɡeɾo l_r
tuli tuli l
waggulu waɡːulu gg
ffe fːe ff
zzaala zːaːla zz
""",
'rw': """rwanda ɾʷanda labialised_r
rwose ɾʷose labialised
ntabwo ntaβʷo labialised_b
hamwe hamʷe labialised_m
twese tʷese labialised_t
kwiga kʷiɡa labialised_k
abigishwa aβiɡiʃʷa shw
buryo βuɾʲo palatalised_r
byose βʲose palatalised_b
imyaka imʲaka palatalised_m
cyane cane cy
icyo ico cy
kujya kuɟa jy
wanjye waɲɟe njy
gushyira ɡuçiɾa shy
nshya nça nshy
gupfa ɡup͡fa pf
urupfu uɾup͡fu pf
ndetse ndet͡se ts
itsinda it͡sinda ts
intsinzi int͡sinzi nts
benshi βenʃi sh
ngo ŋɡo ng
kugirango kuɡiɾaŋɡo ng
cyangwa caŋɡʷa ngw
nka ŋka nk
nkunda ŋkunda nk
mbere mbeɾe mb
imbaraga imbaɾaɡa mb_vs_b
abantu aβantu b
hejuru heʒuɾu j
nyuma ɲuma ny
kumenya kumeɲa ny
nziza nziza nz
cane t͡ʃane c
amazi amazi z
ifaranga ifaɾaŋɡa f
vuga vuɡa v
mu mu m
ku ku k
muri muɾi r
ni ni n
leta leta l
""",
}
for lang, txt in F.items():
    rows, bad = [], 0
    for line in txt.strip().splitlines():
        w, ipa, grp = line.split(" ")
        got = g2p(lang, w)
        if got != ipa:
            print(f"MISMATCH {lang} {w}: expected {ipa} engine {got}"); bad += 1
        rows.append(f"{w}\t{ipa}\t{grp}")
    (ROOT / "packs" / lang / "fixtures.tsv").write_text("word\tipa\tgroup\n" + "\n".join(rows) + "\n", encoding="utf-8")
    print(lang, len(rows), "fixtures", bad, "mismatches")
