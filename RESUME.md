# Kaggle S6E11 — Nerede kaldık? (11 Kasım 2026)

## >>> SIRADAKİ İŞLER (13 Kasım akşamı, kaydedildi)
1. GenPure v1 Kaggle'da çalışıyor (notebook918fd4a3df, Version 1). Bitince: /output sayfasından "Download output" → ext/gp/ →
   python src/merge_tl.py gp → python src/stack_wide.py C=0.03 --plus --v3 --mlm --qmap --q17 --gp → v9a tarzı karışım, fold fold karşılaştır.
2. Sonra GenPure v2'yi başlat: Masaüstü s6e11_genpure_v2.ipynb → Kaggle import, GPU, Save & Run All (Commit), ~4.5 saat.
   Bitince ext/gp2/ → merge_tl.py gp2 → stack_wide ... --gp2.
3. Final seçim şimdilik v9a + v9c (elle).

## Durum
| Gönderim | Ne? | CV | Public LB |
|---|---|---|---|
| v1 `s6e11_submission.csv` | ilk stacking | 0.95042 | 0.95108 |
| v2 `s6e11_submission_v2.csv` | sadece bizim modeller | 0.95083 | 0.95101 |
| v3 `s6e11_submission_v3_wide.csv` | geniş stacking, 35 model | 0.95197 | 0.95223 |
| v4 `s6e11_submission_v4_wideplus.csv` | geniş stacking, 103 model | 0.95224 | 0.95247 |
| v5 `s6e11_submission_v5_lm.csv` | + megayak dil modeli + v3 modellerimiz, 110 model | 0.95232 | 0.95255 |
| v6 `s6e11_submission_v6_fixed.csv` | v5 + ölçek hatası düzeltmesi (test girdileri OOF ölçeğine) | 0.95232 | 0.95263 |
| **v7 `s6e11_submission_v7_mix.csv`** | **v6 + goodpjw2008 bağımsız stack, 50/50** | **0.95249** | **0.95307** ← en iyi |
| v8 `s6e11_submission_v8.csv` | v6 .25 + Sameer .25 + goodpjw .5 | 0.95254 | 0.95306 |

Final seçimi önerisi: **v8 (en yüksek CV) + v7 (en yüksek public, 0.95307)** — ikisi neredeyse aynı (fark gürültü).

Akşam denemeleri (11 Kasım):
- Model torbalamalı stack (`src/stack_bag.py`, 20 torba × %60 üye): CV 0.95228, testte v6 ile aynı (1−corr 0.00013) → katkı yok.
- Private simülasyonu (`src/private_sim.py`, OOF'tan 300 × 240k satır): v8 v7'yi %99, v6'yı %100 çekilişte geçiyor
  (+0.00005 / +0.00024). Final seçimi v8 + v7 doğrulandı. (OOF tabanlı; v7'nin test tarafı kazancını göremez.)
- Hata analizi: v8 her segmentte en iyi tek modelden daha iyi (kör nokta yok). En zor segment "hiç uyarı yok" (%72 satır,
  %0.39 fraud): v8 AUC 0.903, en iyi tek model 0.901.

Ladder dosyası (kullanıcı isteğiyle, 11 Kasım 19:45): areebbb "Three Ladders, Two Steps" submission.csv (public 0.95347, CV yok)
→ ext/ladder/submission.csv, Masaüstü alternative.csv (kullanıcı isteğiyle yeniden adlandırıldı). Format doğru. v8'den farkı 1−corr 0.0017
(v7–v8 farkı 0.00008) → final seçiminde v8'den farklı bir "bahis" olur. Yüklenirse otomatik seçim ladder+v7 alır →
final seçimi ELLE yapılmalı (v8 + ladder veya v8 + v7).
Yüklendi: alternative.csv → public 0.95347 (beklendiği gibi). Final seçimi önerisi: **v8 + alternative** (iki farklı bahis), elle seçilecek.

Araştırma 13 Kasım (geçmiş Playground kazananları):
- S6E10 1. (Chris Deotte, AUC): GPT target-first sınıflandırıcılar stack'in ~%80'ini taşıyor; daha fazla GPT varyantı
  (medium/large/target-anywhere/GPT-Neo) her biri ekliyor (0.96223→0.96262). "Target-last" GPT farklı hata yapar.
  9 TFM (TabPFN-3.5, TabICL, Mitra, LimiX, Kumo…) stack'e +1.4e-4 CV; TabPFN en büyük GPT-dışı ağırlık.
  Stack: logit, L2 LR C=1, test = 5 fold modelin ortalaması. Final: biri public-en iyi, biri en yüksek CV (daha çok üye).
- S6E2 1.: ~150 OOF → Optuna ile alt küme seçimi (~1/10 kaldı) + Ridge; "CV–LB ilişkisine güven", en yüksek CV'yi
  seçmedi (fold overfit şüphesi). Pseudo-label, nonlinear stack, public LB tırmanma işe yaramadı.
- S6E11'de TabICL/Mitra/LimiX tahmini PAYLAŞILMAMIŞ. tabicl 2.2.0 venv'e kuruldu; ilk çalıştırmada HF'den model ağırlığı
  indiriyor → kullanıcı onayı gerekli (otomatik onay reddetti).
- TabICL (13 Kasım): kullanıcı onayıyla ağırlıklar indirildi (~/.cache/huggingface, 362MB). Hız testi (src/tabicl_speed.py):
  20k bağlam, kv_cache=True, MPS → 1637 satır/s, 20k satırda AUC 0.9483. `src/run_tabicl.py NCTX=50000 NEST=4` başlatıldı
  ama bilgisayarı çok zorladığı için kullanıcı isteğiyle durduruldu (hiçbir fold bitmedi). Devam için daha hafif ayar:
  NCTX=20000 NEST=2 CH=2000 (daha az bellek/GPU), ya da Kaggle GPU'da çalıştırmak. stack_wide.py --tabicl=<tag> hazır.
- TabICL hafif mod başlatıldı (13 Kasım): NCTX=20000 NEST=2 CH=2000, nice 19, MPS bellek sınırı 0.5/0.4
  (PYTORCH_MPS_HIGH/LOW_WATERMARK_RATIO), OMP_NUM_THREADS=4. Tag: tabicl_c20k_e2_s0 (cache/tabicl/ fold bazında).
- PUANLAR NEDEN SIÇRADI (13 Kasım): Aman Atar "Rank #1 Q17 Meta Bundle" (amanatar/s6e11-rank1-q17-meta-bundle):
  0.95370 dosyası + arkasındaki 16 modelin OOF+test'i (rank1_q17_streams.npz) → dosya CV ile ölçülebilir hale geldi.
  goodpjw2008 "LM Ladder | Public and CV Up | LB 0.95386": 0.95370 dosyasını CV destekli modellere doğru karıştırdı,
  nested CV +19.5 puan (5/5 fold), public 0.95386. En büyük katkılar: megayak shallow tree (+0.28), daoviet GP+DVAE (+0.14).
  → indirilecek: amanatar/s6e11-rank1-q17-meta-bundle + daoviet/s6e11-gp-dvae-orthogonal-apex (oof_ours/test_ours).
- İndirildi (13 Kasım): ~/Downloads/9.zip → ext/q17 (rank1_q17_streams.npz; etiket + fold %100 aynı), 00.zip → ext/daoviet.
  `stack_wide.py C=0.01 --plus --v3 --mlm --qmap --q17`: 126 üye, 0.95238 (v6 0.95232), 4/5 fold.
  Yeni ağırlıklar: q_sameer_glm10f 0.25, q_gpt2_seed2026 0.24.
  Anchor (0.95370 dosyası) OOF replay 0.95255; testte v6q'dan 4.6× farklı (bağımsız) → karışıma aday.
  `src/mix_v9.py`: v9a (v6q .25 + Sameer .25 + g12 .5) 0.95255; v9b (+anchor .25) 0.95255; v9c (+anchor .5) 0.95255.
  Masaüstü: s6e11_submission_v9a.csv (yüklenmedi), s6e11_submission_v9c_anchor.csv → **public 0.95351** (en iyi; CV destekli).
  Final seçimi önerisi: **v9c + v8** (v9c: CV 0.95255 + bağımsız anchor; v8: tamamen CV destekli yedek).
- DÜZELTME (13 Kasım, `src/anchor_replay.py`): Aman'ın paketteki oof_anchor'ı (0.95255) dosyanın gerçek OOF'u DEĞİL.
  Dürüst replay (anchor testini 16 stream + goodpjw wide stack test'ine regresyon, ağırlıkları OOF'a uygula; etiket kullanılmaz):
  R² 0.9895, OOF 0.95204 (goodpjw2008 ile aynı). Yani 0.95370 dosyası private boyutunda ~0.0005 daha kötü.
  Dürüst anchor ile: v9a 0.95255, v9a+anchor .25 = 0.95251, v9c (anchor .5) = 0.95241.
  → v9c public 0.95351'in bir kısmı public'e uyum. YENİ final önerisi: **v9a (en yüksek CV) + v9c (en yüksek public)**.
  v9a yüklendi → public 0.95306 (v8 ile aynı; beklenen aralıkta). Final seçimi: v9a + v9c (elle işaretlenmeli).
  Public sıralamanın üstü (0.9537–0.9547) CV'de bizden kötü; private'ta sıramızın yükselmesi muhtemel.
- GPT-2 TARGET-LAST (13 Kasım): Kaggle GPU notebook'u hazır: kaggle_notebook/gpt2_target_last.ipynb (+ .py kaynağı),
  Masaüstü kopyası s6e11_gpt2_target_last.ipynb. Lokal kuru test (sahte tokenizer + minik model) uçtan uca geçti.
  Kaggle: GPU (T4/P100) + Internet ON, competition data ekli; önce SMOKE=True (~5 dk), sonra SMOKE=False (~3–4 saat, 5 fold).
  Çıktılar tl_oof_f{k}.npy / tl_test_f{k}.npy (+ hepsi varsa tl_oof.npy/tl_test.npy) → ext/tl/ içine koy →
  `python src/merge_tl.py` → `python src/stack_wide.py C=0.01 --plus --v3 --mlm --qmap --q17 --tl` → mix_v9.py ile karışım.
  Kaggle SMOKE testi (13 Kasım): 20k satırla fold 0 OOF 0.89150, 7.5 dk (kırmızı yazı sadece GradScaler FutureWarning).
  Tam versiyon ~17–20 saat çıkacağı için HAFİF versiyon yapıldı: TRAIN_N=150000, K_SCORE=1 (Masaüstü
  s6e11_gpt2_target_last_light.ipynb). Kullanıcı Kaggle'da import + "Save & Run All (Commit)" ile arka planda çalıştıracak (~5–6 saat).
  13 Kasım ~20:20: Kaggle notebook "notebook2d76724880" Version #1 (GPU T4 x2) commit olarak ÇALIŞIYOR (hafif versiyon).
  Etkileşimli test oturumu durduruldu (kota korunsun). Bitince: notebook sayfası → Output → indir → ext/tl/ → merge_tl.py.
- S6E10 çalkalanma yazıları (13 Kasım): 29. sıra (public 753 → private 29, sadece OOF ile karar), 7. sıra (public 318 → 7).
  Dersler: (1) NN'ler epoch'u skorlanan fold'da seçerse OOF şişer → stacker fazla güvenir; (2) havuz büyüyünce C'yi yeniden ayarla;
  (3) 7.'nin en faydalı modeli "GenPure": sıfırdan küçük generatif transformer (6 katman, 256 genişlik, sütun başına token,
  Bayes log-odds, 8 sıra, 24–36 epoch, seed bag) — public havuzun üstüne her fold'da ekledi.
  Denemeler: C=0.003 0.95228, C=0.03 0.95241 (C=0.01 0.95238); `--nonn` (11 NN üyesi düşürüldü: o_mlpA/o_plrA, realmlp, gbn,
  alex a_888d/a_42eb/a_15d0 = sızıntı kontrolündeki en sapan üyeler) C0.03 0.95236. v9a karışımında hepsi 0.95255, test 1−corr ≤2e-5
  → yeni gönderim gerekmedi (subs/v10_*.csv hazır ama v9a ile aynı).
- GENPURE notebook hazır (13 Kasım): kaggle_notebook/genpure.ipynb (+ .py), Masaüstü s6e11_genpure.ipynb.
  Sütun başına token (nadir sayısal değerler 64 quantile bin), etiket önce, sütun sırası her batch rastgele, 6 katman/256/8 head,
  24 sabit epoch (dürüst OOF), skor = log-mean-exp(8 sıra) log P(y=1,x) − log P(y=0,x). Lokal kuru test (minik model) geçti.
  Kaggle: GPU T4, İnternet gerekmez; önce SMOKE=True. Tahmini ~2–3 saat. Çıktılar gp_* → ext/gp/ →
  `python src/merge_tl.py gp` → `stack_wide.py C=0.03 --plus --v3 --mlm --qmap --q17 --gp [--tl]`.
- 13 Kasım ~21:00: GPT-2 target-last commit (notebook2d76724880) kullanıcı onayıyla DURDURULDU (fold 0'dayken);
  GenPure öncelikli. GenPure Kaggle notebook'u: notebook918fd4a3df (GPU T4 x2, yarışma verisi ekli).
  SMOKE testi (40k satır, 24 epoch): fold 0 OOF 0.86953, 2.9 dk. Tam run "Version #1" commit olarak ÇALIŞIYOR (~4 saat tahmini).
  Bitince: notebook918fd4a3df → Output → indir → ext/gp/ → `python src/merge_tl.py gp` → stack_wide ... --gp.
  GPT-2 target-last daha sonra tekrar başlatılabilir (notebook2d76724880, hafif versiyon hazır).
- Öğretmen (teacher) özelliği (13 Kasım, `src/teacher.py` → cache/teacher.parquet): sadece orijinal 20k ile eğitilmiş
  LGB (iç CV 0.9394) ve GLM; yarışma train'inde etiketsiz AUC 0.9296 / 0.9226. GLM-boosted LGB'ye eklenince
  (`run_v3.py lgb --glm=gen --leaves=3 --teacher`) fold-mean 0.95094 vs 0.95097 → katkı YOK (TE özellikleri zaten kapsıyor).
- GenPure fold 0 (Kaggle log): OOF 0.89389, 43 dk/fold → zayıf (değerleri tek token görüyor, basamak sinyalini kaçırıyor).
  Fikir: GenPure v2 = ondalıklı sayıları tam kısım + kuruş token'ına böl.
- Üye seçimi SONUCU: POOL=50 TOL erken durdu (4–7 üye) 0.95209; MAXK=25 zorunlu 0.95221; ikisi de tüm-126 (0.95238)
  altında (0/5 ve 1/5 fold). Geniş LR stack daha iyi → seçim kullanılmadı.
- Üye seçimi denemesi: `src/stack_select.py` (S6E2 1. tarzı; fold içinde açgözlü ileri seçim + ridge, sonra LR; nested).
- TabICL + TE testi (`src/tabicl_te_test.py`, fold 0, 20k sorgu, 8k bağlam): ham 0.94070 → ham + 24 te_v_ sütunu 0.94380.
  Hâlâ ~0.944 (GBDT/LM 0.950+) → stack'e katkı beklenmiyor. Mac'te 20k bağlam + TE bellek yetmiyor (MPS OOM).
  Not: run_tabicl bağlamı tüm fraud'ları alıyordu (~%47 fraud) — dengesiz.
- TabICL TAMAMLANDI: tabicl_c20k_e2_s0 fold-mean 0.94451; stack'e eklenince ağırlık −0.011, CV 0.95238 aynı → katkı yok.
  v9a / v9c değişmedi (TabICL'siz).
- (eski not) TabICL hafif mod: 5 fold'un 4'ü bitti (cache/tabicl/tabicl_c20k_e2_s0_f0..f3.npz), kullanıcı isteğiyle durduruldu.
  Devam: aynı komut (kaldığı yerden sürer, ~3 dk): PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.7 PYTORCH_MPS_LOW_WATERMARK_RATIO=0.6
  OMP_NUM_THREADS=4 nice -n 19 .venv/bin/python -W ignore -u src/run_tabicl.py NCTX=20000 NEST=2 CH=1000
  Sonra: stack_wide.py ... --q17 --tabicl=tabicl_c20k_e2_s0 ve mix_v9.py (v6q dosya adını güncelle).
- amanatar/s6e11-sovereign-oof-test-and-orthogonal-vault (79MB, CC0): bağımsız stack, OOF 0.95257, public 0.95313,
  aynı fold'lar (folds_skf5_seed42.npy) → v8 karışımına 4. bileşen adayı.
- dosomethingbetter/s6e11-gpt2-replica-best (463MB): orijinal veriyle eğitilmiş GPT-2 replica checkpoint (LM eğitiminin 1. adımı).

Kontrol 12 Kasım: yeni dil modelleri (hepsi CC0, aynı fold'lar):
- goodpjw2008/s6e11-compact-lm-seed7 (v3, 34MB): lm7_oof_5fold.npy (AUC 0.9494) + lm7_test_5fold.npy (5 fold ort.). HAZIR.
- goodpjw2008/s6e11-target-first-gpt2-seed-2026 (8MB): gpt2_s2026_oof_5fold.npy (0.95014, masaya ile korelasyon 0.989)
  + gpt2_s2026_test_f0.npy (şimdilik sadece fold-0 modeli; diğer 4 fold sonra eklenecek).
- megayak/s6e11-target-first-lm 12 Kasım'da güncellenmiş (bizdeki kopya 11 Kasım).
- daoviet/s6e11-gp-dvae-orthogonal-apex: açıklamasız, çoğu ladder dosyası → kullanılmadı.
- İndirildi (12 Kasım): 213archive.zip → ext/lm7, 2123.zip → ext/g2026, 3333.zip → ext/mlm_new.
  megayak dosyası bizdekiyle AYNI (SHA eşleşiyor) → değişiklik yok.
  lm7 fold-mean 0.94944 (masaya GPT-2 ile korelasyon 0.97); g2026 0.95017 (0.99).
  `stack_wide.py ... --qmap --lm7 [--g2026]`: 0.95233 (v6 0.95232) → fark yok, yeni gönderim yapılmadı.
  g2026 ağırlığı GPT-2'ler arasında paylaştırıyor (0.60 → 0.41 + 0.35) ama test dosyası şimdilik tek fold modelinden.
  YAPILACAK: g2026'nın 5 fold test dosyası yayınlanınca tekrar dene (komut aynı, test dosya adı değişebilir).

Kontrol 11 Kasım 19:10: public sıra 150 / ~1500. Son 6 saatte yeni OOF bankası yok (en yenisi 1 gün önce: aynı aileler).
Yeni notebook'lar çoğunlukla ladder varyantları. Bir sonraki kontrol: son hafta (24–27 Kasım).

Final seçimi planı: v4 + v3. Yarışma bitişi: 30 Kasım 2026, 23:59 UTC.

## Yarıda kalan iş: kendi modellerimizi güçlendirmek (adım 1)
Yeni özellikler (`src/te3.py`: 71 anahtar, 13 ortak çift, değer sayıları) ve `src/run_v3.py` hazır.

Bitenler:
- v3 GLM: 0.95025
- v3 GLM'den başlayan LightGBM (3 yaprak): seed 0–3 bitti → 0.95095–0.95102
- v3 GLM'den başlayan LightGBM (4 yaprak, lr 0.02): 0.95094
- v3 GLM'den başlayan XGBoost: seed 0 → 0.95084
- v3 GLM'den başlayan CatBoost: seed 0 → 0.95059

Kalanlar:
1. Seed eğitimlerini bitir (~25 dk):
   ```
   .venv/bin/python -u src/run_v3.py lgb --glm=gen --leaves=3 --seed=4
   .venv/bin/python -u src/run_v3.py xgb --glm=gen --seed=1
   .venv/bin/python -u src/run_v3.py xgb --glm=gen --seed=2
   .venv/bin/python -u src/run_v3.py cat --glm=gen --leaves=3 --lr=0.08 --seed=1
   ```
2. Stacking: `.venv/bin/python -W ignore src/stack_wide.py C=0.01 --plus --v3` → v4 (0.95224) ile fold fold karşılaştır.
3. Daha iyiyse masaüstüne `s6e11_submission_v5.csv` olarak kopyala ve yükle.

## Kurulum (klasör taşındıktan sonra yapıldı)
- Python ortamı: `.venv` (Python 3.12; pandas, scikit-learn, lightgbm, xgboost, catboost, torch). Yoksa:
  `/Library/Frameworks/Python.framework/Versions/3.12/bin/python3.12 -m venv .venv && .venv/bin/pip install pandas numpy scikit-learn lightgbm xgboost catboost pyarrow scipy torch`
- LightGBM için `brew install libomp` gerekli (kurulu).
- `cache/*.npz` dosyaları yoksa: `src/digit_te.py`, `src/te2.py`, `src/te3.py` sırayla çalıştırılır (~1 dk, sonuçlar aynı).
- Kontrol: `src/stack_wide.py C=0.01 --plus` → fold-mean 0.95224 vermeli (v4).

## Adım 1 TAMAMLANDI (11 Kasım)
- Tüm seed'ler bitti: v3 LightGBM 5 seed, XGBoost 3 seed, CatBoost 2 seed.
- Sadece bizim modeller: 0.95085 → 0.95112.
- Geniş stacking + v3: 0.95225 (v4: 0.95224) → fark yok, yeni gönderim gerekmedi. v4 en iyi gönderim olarak kalıyor.

## Tüm veriyle yeniden eğitim: YAPILMADI (bilinçli karar)
Stacking ağırlıklarına bakıldı: en büyük ağırlıklar paylaşılan modellerde (GPT-2 0.82, Sadam v6 0.36/0.32, megayak 0.20, TabPFN 0.18).
Bizim modellerin ağırlıkları küçük (+0.08 ... -0.11) ve birbirini götürüyor → onları yeniden eğitmek testi neredeyse değiştirmez.
Ağırlıklı paylaşılan modellerin kodu elimizde olmadığı için onlar yeniden eğitilemez.

## v5: megayak dil modeli eklendi (11 Kasım)
- ~/Downloads/5archive.zip → ext/mlm (lm_oof.npy AUC 0.95043, masaya GPT-2 ile korelasyon 0.98).
- `src/stack_wide.py C=0.01 --plus --v3 --mlm`: 110 model, fold-mean 0.95232 (v4: 0.95224), 5 fold'un 4'ünde daha iyi.
- Masaüstü: s6e11_submission_v5_lm.csv → **Public LB 0.95255** (en iyi; v4 0.95247). Final seçimi: v5 + v4.

## v6: ölçek hatası düzeltmesi (11 Kasım)
- HATA: megayak'ın lm_test.npy dosyası 0–1 arası sıralama, lm_oof.npy ise log-odds. v5'te test girdisi yanlış ölçekteydi
  → bu modelin testteki etkisi ~1/8'e düşmüştü. OOF'ta simüle edilen maliyet: ~0.00005.
- DÜZELTME: `src/stack_wide.py ... --qmap` her modelin test tahminini OOF dağılımına eşler (sıralama → OOF quantile).
  Komut: `src/stack_wide.py C=0.01 --plus --v3 --mlm --qmap` → subs/stack_wide_plus_v3_mlm_qmap_C0.01.csv.
- Diğer tüm modellerde test/OOF yayılım oranı 0.99–1.03 (sorun yok).
- Final seçimi önerisi: **v6 + v5**.

## İnternet araştırması (11 Kasım)
- Forum: Yash Teotia "Probing the public board, simulated on OOF" (discussion/757897): public'e göre ayar
  +0.00027 public / −0.00010 private → ladder dosyaları muhtemelen private'ta düşer. Ayrıca: test tahminleri OOF'tan
  daha pürüzsüz; çok sayıda +/− ağırlıklı stack bunu büyütür; **bağımsız iki stack'in ortalaması** CV'de bedava,
  public'te 0.95306 vermiş.
- Bizim v6: 60 pozitif / 50 negatif ağırlık. Negatifsiz stack (`src/stack_nonneg.py`) CV 0.95194 (−0.0004),
  %50 karışım 0.95220 → kullanılmadı. v6'da test/OOF uyumu zaten iyi (qmap sayesinde): 1−korelasyon test 25e-4 < OOF 33e-4.
- Chris Deotte "Sharing Code for 500 Models" (discussion/756276): geçmiş 1.lik çözümleri; S6E10 1.lik = TFM + LLM.
- elevenp1gff GitHub yazısı (public 0.95302): kazananlar digit-prefix TE (+0.0026), GPT-2 target-first (+0.0018),
  200 üyeli public stack (+0.00023); pseudo-labeling zarar (0.9505→0.9478), TabPFN/FT-Transformer kazanç yok.
- v7 (11 Kasım): goodpjw2008/s6e11-fraud-series-artifacts (~/Downloads/1111archive.zip → ext/gstack, sadece wide_* dosyaları).
  goodpjw wide_lm_stack nested OOF 0.95257 (v6 0.95232). 1−rankcorr OOF 0.0022 vs test 0.0087 (testte 4× fark → ortalama faydalı).
  `src/mix_gstack.py`: 50/50 logit-rank karışım CV 0.95249 (5/5 fold'da v6'dan iyi) → Masaüstü s6e11_submission_v7_mix.csv.

## Üçüncü bağımsız stack adayı (11 Kasım)
- Sameer Shaikh "Wide Pooled Stack, Every Bank Found" (code/sameershaikh27/s6e11-fraud-wide-pooled-stack-every-bank-found):
  219 üye / 23+ kaynak (2. GPT-2, digit CNN, FT-Transformer, kendi üyeleri), nested CV 0.95252, public LB ~0.9527.
  Çıktıda oof.csv (id, is_fraud, nested_winner) + submission.csv (rank/NTE) var → v7 ile 3'lü ortalama CV ile ölçülebilir.
- Yash Teotia'nın wide stack'inin sadece test dosyası var (submission_wide.csv), OOF yok → CV ile ölçülemez.
- İndirildi: ~/Downloads/results.zip → ext/sameer (oof.csv, submission.csv; id/etiket doğrulandı). Sameer tek başına 0.95253.
- Bulgu: testte Sameer ≈ v6 (fark oranı 0.7); goodpjw ikisinden de farklı (4–9×) → v7'nin kazancı goodpjw'den.
- v8 = v6 .25 + Sameer .25 + goodpjw .5 → CV 0.95254 (v7 0.95249), 4/5 fold'da iyi; testte v7'ye çok yakın (1−corr 0.00008).

## Kendi ikinci stack'imiz (11 Kasım): işe YARAMADI
- Kendi stack varyantlarımızın hepsi testte v6 ile neredeyse aynı (test farkı / OOF farkı ≤ 1) → aynı üyeler, bağımsız değil.
- `src/stack_B.py`: v6'da olmayan kaynaklardan (goodpjw artifacts + refit test dosyaları, Malyshev, 2 LM) 43 üyeli stack.
  CV 0.95205; v6'ya göre fark OOF 0.0022 → test 0.0013 (bağımsız değil). v6+g12+B = 0.95241 < v7 0.95249.
- Sonuç: v7'nin bağımsızlığı goodpjw'nin elimizde olmayan üyelerinden geliyor. v7 en iyi.

## Hata avı (11 Kasım, v6 sonrası): başka hata bulunamadı
- Sızıntı kontrolü (`src/leak_check.py`): her modelin konsensüsle uyumu OOF'ta vs testte. Yüksek ağırlıklı modellerde
  (gpt2, mlm, s_v6, m_glm, b_gb) fark ~0 veya negatif → sızıntı yok. Büyük farklar NN'lerde (bizim mlp/plr dahil) =
  fold'lar arası kalibrasyon farkı, sızıntı değil.
- Fold içi sıralama normalizasyonu (`src/stack_foldrank.py`): 0.95230–0.95231 (v6 0.95232) → fark yok.
- Test tarafı: bank test dosyaları zaten refit (varsa), megayak için refit_ kullanılıyor.
- Sonuç: v6 mevcut bilgiyle tavanda. Daha büyük artış ancak yeni türde bir modelden (yeni dil modeli / TabPFN) gelir.

## Segment bazlı stacking (11 Kasım): işe YARAMADI
- `src/stack_seg.py`: model × segment (risk bayrağı / doğrulama yok) etkileşimleri → 0.95228 (temel 0.95232), 5 fold'un 2'sinde iyi.

## Stacking karışımı (11 Kasım): işe YARAMADI
- `src/stack_blend.py`: iç içe CV'li hill-climbing sıralama ortalaması + LR stacking karışımı.
  En iyisi saf LR (alfa=0): 0.95232. Hill-climbing tek başına 0.95204; her karışım daha kötü.

## Kendi dil modelimiz (fikir 2): değerlendirme
- megayak'ın `lm_member.py` (CC0, ext/mlm_code/) incelendi: GPT-2 small, kat başına 8 epoch × ~560k satır,
  + 20k satırlık "replica" ön eğitimi (60 epoch), 10 sıra ile skor. bf16 kullanıyor (Kaggle T4/P100'de yok → fp16'ya çevirmek gerek),
  Windows'a özel satır var (ctypes.windll). Tahmini süre Kaggle GPU'da ~15–20 saat, 12 saatlik oturum sınırı nedeniyle
  checkpoint'lerle birden fazla oturum. Beklenen kazanç ~+0.0001 (3. dil modeli, mevcutlarla ~0.98 korelasyon).

## Kendi fikrimiz: orijinal veriyle satır "parmak izi" (11 Kasım): işe YARAMADI
- `src/fingerprint.py`: 6 yüksek kardinaliteli sütunda her satırı 20k orijinal satırla eşleştirdi (cache/fingerprint.parquet).
- Bulgu: hiçbir satır tek bir orijinal satırla 3'ten fazla sütunda eşleşmiyor → satırlar kopyalanmamış,
  sütun değerleri ayrı ayrı örneklenmiş. Eşleşen satırların etiket oranı tek başına AUC 0.61 ama mevcut encoding'lerle örtüşüyor.
- En iyi modele eklendi (`run_v3.py ... --fp`): fold-mean 0.95088 vs 0.95097 → biraz kötü. Kullanılmadı.
- Aynı sebeple "yarışma verisi içinde benzer satırlar" fikri de büyük ihtimalle boş çıkar.

## Round 3 sonucu (11 Kasım): iyileşme YOK
- Malyshev paketi (~/Downloads/11archive.zip → ext/maly; satır/fold doğrulandı): 21 yeni model eklendi
  (`--maly`, good_* kopyalar atlandı) → 132 model, fold-mean 0.95233 (v5 0.95232). Fark yok.
- Girdileri sıralamaya çevirmek (`--rank`) da aynı: 0.95232–0.95233.
- megayak notebook çıktısı yerine .ipynb inmişti; benzer modeller olduğu için denenmedi.
- Sonuç: Bu yoldan alınabilecek kazanç tükendi. v5 (LB 0.95255) en iyi gönderim olarak kalıyor.

## Round 3 kaynakları (11 Kasım)
- malyshevdanil/s6e11-pooled-stack-v9 (127MB, CC0): pool_bank.npz = 32 seçilmiş OOF/test (lazyyeou, Nilanjan, goodpjw artifacts, Malyshev), pool_manifest.json. public_anchor.csv'nin OOF'u YOK → kullanılmayacak.
- megayak notebook çıktısı (s6e11-per-value-digit-te-shallow-tree-stack, "Download notebook output"): 8 model, oof_/test_/refit_*.npy (glm_boost_c, glm_cnt, lgb_raw, lgb_te20, xgb_te20 yeni).

## İlk sıralar ne yapıyor? (11 Kasım incelemesi)
- 0.9533–0.9537 dosyaları "ladder" karışımları: başkalarının public gönderim CSV'lerini birbirine ekleyip
  public LB'ye bakarak ağırlık ayarlıyorlar (ör. areebbb "Three Ladders", 0.95347). Kendi yazarları:
  "LB'de kazanan her adım CV'de kaybediyor", "private %80'de sönebilir". OOF yok, CV yok.
- CV ile desteklenen en iyi public seviye: goodpjw2008 Part 12, 200 model / 12 kaynak, nested CV 0.95252, LB 0.95298.
- Bize göre fark ~0.0003 CV. Eksik kaynaklar: megayak target-first LM (megayak/s6e11-target-first-lm,
  CC0, 4MB, lm_oof.npy + lm_test.npy, 5 fold tamam; ikinci bir dil modeli), lazyyeou, Nilanjan_Saha123,
  Malyshev Danil, Vladimir Demidov RealMLP, queyrusi, Sameer Shaikh.
- Final seçimi önerisi: biri CV-destekli (v4), diğeri isteğe bağlı public-LB odaklı bir dosya olabilir.

## Sonraki fikirler
- Test tahminleri için tüm veriyle yeniden eğitim (~+0.0002 LB)
- Pseudo-labeling (deneysel)
- Birden fazla stacking'i birleştirmek

## Kaynak notları (paylaşırsan)
GPT-2 modeli: Masaya Kawamata (CC BY 4.0) · 17 model: MathsOnChain (CC BY 4.0) · diğer bankalar CC0 / Apache 2.0.
- GENPURE V2 hazır (13 Kasım): kaggle_notebook/genpure_v2.ipynb (+ .py), Masaüstü s6e11_genpure_v2.ipynb. Fark: her ondalıklı
  kolon tam sayı + kuruş olmak üzere 2 token (30 token/satır). Çıktılar gp2_oof_f{k}/gp2_test_f{k}. Lokal mini test geçti.
  GenPure v1 commit'i bitince (GPU tek oturum) Kaggle'da import + Save & Run All (Commit). Tahmini ~55 dk/fold.
  Entegrasyon: ext/gp2/ içine koy → python src/merge_tl.py gp2 → python src/stack_wide.py C=0.03 --plus --v3 --mlm --qmap --q17 --gp2 (bayrak eklendi).
- YENİ BANKA TARAMASI (13 Kasım 22:30): queyrusi "Fraud shared digit CNN" (ext/qcnn: predictions.npz CNN 0.94974,
  gen_predictions.npz GEN GLM-boost 0.95107; bizim fold'larla %100 aynı) → stack_wide --qc bayrağı eklendi.
  Stack C=0.01 +q17+qc: 0.95238 (qc'siz 0.95238) → katkı yok. Sameer stack güncel sürüm ext/sameer2: 0.95256 (eski 0.95253),
  testte eskisiyle 1−corr 0.0004. src/mix_v10.py: v10a (v6qc .25 + sam2 .25 + g12 .5) 0.95256 vs v9a 0.95255 → gürültü,
  YENİ GÖNDERİM YOK. subs/v10a.csv yedekte duruyor.
- GENPURE V1 SONUCU (14 Kasım ~00:30): 5-fold OOF 0.89412 (fold 0.894/0.893/0.902/0.895/0.886), GPT-2 LM'lerle korelasyon ~0.70.
  ext/gp + oof/gp_*.npy. Stack +gp C=0.01: 0.95238 (gp'siz 0.95238) → katkı yok. Karışım v11a (v6gp .25 + sam2 .25 + g12 .5)
  0.95256 vs v9a 0.95255 → gürültü, gönderim yok. İndirme yolu: tarayıcıda /api/i/kernels.KernelsService/ListKernelSessionOutput
  (kernelSessionId) → downloadUrl (kaggleusercontent, curl ile çekilebilir).
  Sıradaki: GenPure v2 (rakam tokenları) Kaggle'da başlatılabilir; v1 zayıf kaldığı için beklenti düşük-orta.
- GENPURE V2 BAŞLADI (14 Kasım ~00:45): aynı notebook (notebook918fd4a3df) Version 2, run id 369300548; v1 koduna tek satırlık
  exec(...) rakam bölme eklendi. Log: (699960, 32), vocab 6267 → doğru. Çıktı adları yine gp_oof.npy/gp_test.npy → ext/gp2/gp2_*.npy
  olarak indirilecek. Tahmini bitiş ~4–5 saat.
- GENPURE V2 BİTTİ (14 Kasım sabah): 5-fold OOF 0.94694 (0.9461/0.9470/0.9528/0.9478/0.9412) — v1 0.894'ten çok iyi.
  Çıktılar henüz indirilmedi (tarayıcı JS kontrolü geçici olarak yanıt vermedi). Sonraki adım: ListKernelSessionOutput
  {kernelSessionId:369300548} → ext/gp2/gp2_oof.npy, gp2_test.npy → merge_tl.py gp2 → stack_wide --gp2 → mix_v10 v12a.
- GENPURE V2 STACK SONUCU: ext/gp2 + oof/gp2_*.npy indirildi (5 fold, OOF 0.94694). GPT-2 LM'lerle korelasyon 0.94–0.95
  (yani aynı bilgiyi taşıyor). Stack +gp2 C=0.01: 0.95238 (değişmedi). Karışımlar v12a 0.95256 / v12b 0.95255 / v12c 0.95252
  vs v9a 0.95255 → gürültü, GÖNDERİM YOK. Sonuç: yeni model ailesi denemeleri (GenPure v1/v2, digit CNN) stack tavanını aşamadı.
  Final seçim değişmedi: v9a + v9c.
- HEPSİ BİR ARADA (14 Kasım öğlen): stack +qc +gp +gp2 (130 üye) C=0.01 0.95238, C=0.03 0.95242 (yenisiz C=0.03 0.95241).
  v13a = all03 .25 + sam2 .25 + g12 .5 → 0.95257 (v9a 0.95255), 4/5 fold'da iyi; fark çok küçük (+0.00002).
  Masaüstü s6e11_submission_v13a.csv (format doğru). İsteğe bağlı gönderim; final seçimi v9a+v9c, v13a public'te iyi gelirse v9a yerine düşünülebilir.
- v13a YÜKLENDİ: public 0.95310 (v9a 0.95306, CV 0.95257 vs 0.95255) → hem CV hem public'te v9a'dan iyi.
  YENİ FİNAL SEÇİMİ ÖNERİSİ: v13a + v9c (elle seçilecek).
- ARAŞTIRMA (14 Kasım, ~30 dk): Kaggle S6E11 tartışmaları + S6E10 1.lik yazısı + elevenp1gff GitHub (S6E11 public 20., 45+ negatif sonuç).
  Bulgular: (1) CV tabanlı herkes ~0.9525–0.9528 OOF'ta tıkanmış; tepe public puanlar ladder/probing. (2) Public LM'ler zaten
  replica ön eğitimli; S6E10'da kazanç GPT-2 medium/large varyantlarından geldi ama T4'te yapılamaz (çok pahalı). (3) Sabit ağırlık >
  öğrenilmiş ağırlık; logit vs rank karışımı bizde fark yok (0.95256 vs 0.95257). (4) S6E10 shake-up: 959 sıra yükselen / 2072 sıra düşen
  var → CV tabanlı seçim doğru. Sonuç: yeni uygulanabilir fikir yok; final v13a + v9c, 24–27 Kasım son banka taraması.
- GENEL ARAŞTIRMA (14 Kasım, model geliştirme tekniklerine odaklı): TabArena/TFM'ler (TabPFN-3, TabICLv2), TabM, RealMLP,
  stacking iyi uygulamaları, target encoding, dengesiz veri (class weight/focal), distillation, otomatik özellik üretimi (CAAFE, LLM-FE),
  LightGBM ayarları. Sonuç: çoğunu zaten yapıyoruz ya da denedik (L2 LR stack, OOF+smoothing TE, seed bag, TabPFN/RealMLP/TabICL
  public üyeler stack'te). Yeni deneme değeri olan tek aday yok; TFM'ler 700k satırda alt-örnekleme ister ve yerelde bilgisayarı zorladı.
- GPT-2 TARGET-LAST YENİDEN BAŞLADI (14 Kasım): notebook2d76724880 Version #2 (hafif: TRAIN_N=150000, K_SCORE=1, GPU T4 x2,
  internet açık). Log ilk satırı doğru. Tahmini ~5–6 saat. Bitince ext/tl/ → merge_tl.py tl → stack_wide ... --tl → mix_v10 v14a vs v13a (0.95257).
- ARAŞTIRMA 3 (14 Kasım akşam): train/test tam satır kopyası YOK (699960 benzersiz, test eşleşmesi 0). S6E10 4./7./9. yöntemleri:
  AO-ARM sıfırdan 32 sıra (4.), GenPure 8 sıra × 16 seed (7.), train+test MLM ön eğitimi Q-FT (+2e-4 private, 9./11.).
  Bize olası: GenPure v2'yi daha çok seed/sıra ile (Kaggle GPU) — ama v2 LM'lerle 0.94 korele, kazanç beklentisi düşük.
- GPT-2 TARGET-LAST SONUCU (15 Kasım): 5-fold OOF 0.93516 (0.937/0.934/0.943/0.930/0.935), target-first LM'lerle korelasyon 0.83–0.84.
  ext/tl + oof/tl_*.npy. Stack C=0.03 + tüm yeniler + tl: 0.95242 (tl'siz 0.95242) → katkı yok. v14a 0.95256 / v14b 0.95256 vs v13a 0.95257
  → GÖNDERİM YOK. Final seçimi değişmedi: v13a + v9c. Kaggle GPU boş.
- ORİJİNAL VERİYİ EĞİTİME EKLEME (15 Kasım, `src/orig_aug.py`, 5 fold, düz LGBM + te3 anahtarları): base 0.94932;
  TE istatistiklerine orijinal 20k ekle 0.94924 (−0.00007); orijinal satırları eğitime de ekle W=1 0.94895 (−0.00036), W=0.3 0.94908 (−0.00023).
  → ZARARLI. Orijinal veri yarışma verisinden farklı dağılımda (sentetik üretim bozulmaları); kullanılmadı. Final değişmedi: v13a + v9c.
- GPT-2 TOKEN ANAHTARLARI (15 Kasım, `src/tok_te.py`): değerleri GPT-2 tokenizer'ı ile böl (ilk token, ilk 2 token, tam kısım tokenları) → TE.
  18 anahtarın 14'ü mevcut rakam anahtarlarıyla birebir aynı çıktı (yeni bilgi sadece amount/balance tk1/tk12). 5 fold düz LGBM:
  base 0.94919, +token 0.94922 (+0.00003, gürültü) → kullanılmadı. Rakam anahtarlarımız GPT-2 token sınırlarını zaten kapsıyor.
- KESİN DEĞER ÇİFTLERİ (15 Kasım, `src/pair_te.py`): 6 ondalıklı kolonun 15 kesin değer çifti (ör. velocity+risk) → TE (+ etiketsiz sayım).
  İpucu: çifti başka satırla paylaşan satırlarda fraud %1.4, paylaşmayanlarda %5.7 (velocity+risk). Düz LGBM 5 fold: base 0.94919,
  +çift TE 0.94937 (+0.00018, 4/5 fold), +sayım 0.94934. AMA stack'e üye olarak (--pair / --pairbase bayrakları): 0.95242 → 0.95242, katkı YOK.
  Yorum: GPT-2 LM üyeleri satırı bütün olarak gördüğü için bu ortak bilgiyi zaten taşıyor. oof/pair_lgb_*.npy kayıtlı. Final değişmedi: v13a + v9c.
- ARAŞTIRMA 4 (15 Kasım, "stack'e yeni bilgi nasıl girer"): S6E10 1. (Deotte) yazısı + repo, S6E10 29. yazısı, S6E9 1. repo,
  elevenp1gff, elm-as/PCCF, S6E11 tartışmaları (759313, 758700, 756276).
  * S6E10'da stack'e YENİ bilgi getiren tek şey FARKLI GPT varyantlarıydı: GPT-2 large (+1.1e-4 CV), target-anywhere + medium (+0.5e-4),
    daha çok varyant (+0.8e-4). Kendi XGB/RealMLP'leri GPT varken 0 kattı. 29. sıra: "dürüst her yeni üye stack'in ±0.00001'inde".
  * Önemli ayrıntılar: replica (orijinal veride 60 epoch GReaT) başlangıcı 8 epoch'a göre +1.2e-3; skorlamada 30 rastgele kolon sırası + logsumexp;
    değerleri orijinal yazımıyla yaz; GPT-2'nin kendi tokenizer'ı. Üretici örnekleme sıcaklığı ~0.7 (29. sıra kolon başına T fit ile doğruladı).
  * S6E9 1.: GPT-2 BPE parçaları her modele +2e-4 kattı (bizde test edildi: rakam anahtarları zaten kapsıyor).
  * Bizde denenmemiş ve ucuz: (a) etiketsiz yardımcı özellik (her kolonu diğerlerinden tahmin et, artık) +1e-4 (29. sıra, LGBM düzeyinde);
    (b) public NN üyelerinin skorlanan fold'da erken durması (--nonn zaten denendi). Kalan gerçek kaldıraç = yeni GPT-2 varyantı
    (target-anywhere / medium), T4'te pair başına 30–50 saat → 15 günde ancak 1 tane, kazanç beklentisi ~+0.5e-4–1e-4.
- GPT-2 TARGET-ANYWHERE (15 Kasım, kullanıcı isteğiyle): kaggle_notebook/gpt2_target_anywhere.py (+ .ipynb; Masaüstü s6e11_gpt2_anywhere*.ipynb).
  Başlangıç: public CC0 replica dataset "dosomethingbetter/s6e11-gpt2-replica-best" (orijinal 20k'da GReaT GPT-2). GReaT metin biçimi,
  25 alan (etiket dahil) her satırda rastgele sırada, tüm tokenlarda LM kaybı, 1 epoch; skor = K sırada logsumexp(lp|1) − logsumexp(lp|0).
  2×T4: GPU başına bir işçi süreç, fold'lar paylaştırılır. Etiket yazımı (0/1, False/True, 0.0/1.0) replica kaybına göre otomatik seçilir.
  Kaggle notebook: notebook16f1caca6f (emreobanmm), hücre = zlib+base64 exec (Kaggle editörü girintiyi bozmasın diye).
  Version 1 = SMOKE (hız ölçümü). Sonra SMOKE=False, FOLDS=[0,1,2] ve [3,4] ayrı versiyonlarda. Çıktılar ta_oof_f{k}/ta_test_f{k}.npy →
  ext/ta/ → python src/merge_tl.py ta → python src/stack_wide.py C=0.03 --plus --v3 --mlm --qmap --q17 --gp --gp2 --qc --ta (bayrak eklendi).
  SMOKE sonucu (Version 2, 15 Kasım): V1 OOM (etiket seçimi 512 satır tek parti) → düzeltildi. Replica etiket yazımı: False/True (kayıp 1.2314 ≈ 0/1 1.2315).
  Replica sıfır-atış AUC 0.476 (2000 satır; zayıf işaret), 300 adım sonra 0.548. HIZ (T4, GPU başına): eğitim 33 satır/s, skor 23 satır/s (K=2)
  → tam fold ≈ 10 saat. 5 fold = 3 oturum ≈ 30 saat GPU kotası. Hafif seçenek: TRAIN_N=250k, K=1 → fold ≈ 4.8 saat, toplam ≈ 15 saat.
- TAM ÇALIŞMA BAŞLADI (15 Kasım ~07:05 TR): kullanıcı "tam ayar" seçti. notebook16f1caca6f Version 3 "full folds 0-1" (2×T4, GPU başına 1 fold),
  tüm satırlar, 1 epoch, K=2, eğitim koruması 270 dk, oturum koruması 11.4 saat (test skorunda gerekirse K=1). Beklenen süre ~10–10.5 saat.
  SIRADAKİ: bitince çıktıları indir (ListKernelSessionOutput → ext/ta/), sonra aynı notebook'ta FOLDS=[2, 3] (Version 4), ardından FOLDS=[4] (Version 5).
  Hücre: kaggle_notebook/gpt2_target_anywhere.py'de FOLDS satırını değiştir → zlib+base64 tek satır → editöre yaz → Save & Run All.
  5 fold bitince: python src/merge_tl.py ta → python src/stack_wide.py C=0.03 --plus --v3 --mlm --qmap --q17 --gp --gp2 --qc --ta → mix_v10 (v13a ile karşılaştır).
- TARGET-ANYWHERE SONUCU (15 Kasım akşam): Version 3 bitti (33379 s ≈ 9.3 saat GPU). Eğitim kaybı ~0.59/token, ama
  OOF AUC fold 0 = 0.58176, fold 1 = 0.60017 → BAŞARISIZ (rastgeleye yakın). Sebep: 1 epoch tüm-token LM kaybında etiket koşullaması
  öğrenilmiyor (sinyal ~150 tokenda 1 token; S6E10'da 24 epoch). Model ağırlıkları kaydedilmedi → "etiket sonda" okuması da denenemez.
  KARAR: oturum 2–3 BAŞLATILMADI (GPU kotası korunsun). Final değişmedi: v13a + v9c.
- LM YOĞUNLUK / SIRA-YAYILIMI (15 Kasım akşam, `src/lm_density.py`): lm7 fold-0 dosyası (n0,10 sıra,2 etiket) log P(x|y) içeriyor.
  Yeni özellikler: satır yoğunluğu log P(x) (tek başına AUC 0.78), sıralar arası log-odds std/aralık (0.51). Fold 0 içinde iç 5-fold:
  v13a tek 0.95178; LR(v13a) 0.95171, +yoğunluk 0.95169, +yayılım 0.95161, +hepsi 0.95153; LGBM hepsi ≤0.9505 → katkı YOK.
- ARAŞTIRMA 5 (15 Kasım akşam, "rakipler CV'de de önde mi?"): alexchilton "Shallow-Tree Stack | LB 0.9539" (public 0.95417) incelendi.
  Kendi dürüst stack'i: 167 üye, C 0.01, held-out 0.95262 (bizim v13a 0.95257 ile aynı seviye). Başlıktaki 0.954 puanı
  %90 public ladder dosyası (Aman 0.95370 / areebbb 0.95388) + %10 kendi stack'i. Yazarın kendi etiketli satır replay'i:
  0.95370 dosyası OOF'ta 0.95186 (bizden 70 puan kötü); ladder adımlarının private kazancı ortalama −1.6e-4, private kazanç olasılığı %9.
  goodpjw2008 Part 12 nested 0.952565. SONUÇ: CV'de kimse belirgin önde değil (0.9525–0.9526 tavanı); public üstü ladder/probing.
  Final seçim değişmedi: v13a (CV) + v9c (public bahis).
- ARAŞTIRMA 6 (15 Kasım gece): Leaderboard tepesi 0.95862 (Smart Manoj, 140 gönderim), 0.95604, 0.95568; 4.–49. sıra 0.9541–0.9546 (çoğu aynı
  public dosyalar: 0.95422/0.95417 kümeleri). Biz 183. (0.95351). Yash Teotia simülasyonu (disk. 757897): public probing +0.00027 public, −0.00010 private;
  10 Kasım'da 0.9520 üstündeki 296 takımın 130'u 10 ortak skoru paylaşıyor. Dürüst nested CV tavanı hâlâ ~0.9526.
  YENİ/GÜNCEL BANKALAR (indirilmedi, kullanıcı onayı bekleniyor): goodpjw2008/s6e11-target-first-gpt2-seed-2026 v2 (gpt2_s2026_test_5fold.npy, 15 Kasım,
  10 MB — satır 130'daki YAPILACAK), dariushafshar/s6e11-golem-oof-library (77 MB), sometimessubodh/ps6e11-dataset (131 MB),
  sk20220623/s6e11-oof-predictions (173 MB), alexchilton/s6e11-oof-predictions (güncel, 230 MB).
- YENİ BANKALAR (15 Kasım gece, kullanıcı onayıyla indirildi → dl/*.zip, ext/{g2026v2,golem,subodh,sk,alexc}): `src/new_banks.py` → ext/newbank/bank.npz
  (43 üye: golem b–g, subodh 11, sk 26; golem a/h/i skorlanan fold'da erken durduğu için alınmadı; alexc eski ext/alex ile birebir aynı).
  stack_wide yeni bayraklar: --nb, --g26 (seed 2026 5-fold test). C=0.03: 0.95242 → +g26 0.95242, +nb 0.95247, +nb+g26 0.95248 (4/5 fold).
  mix_v10: v15a = nb03 .25 + sam2 .25 + g12 .5 → 0.95259 (v13a 0.95257), 5/5 fold'da v13a'dan iyi. Masaüstü s6e11_submission_v15a.csv.
  ÖNERİ: final v15a + v9c (v15a, v13a'nın yerine). Public sonucu bekleniyor.
- v15a YÜKLENDİ: public 0.95310 (v13a ile aynı). CV en yüksek (0.95259) → FİNAL SEÇİMİ: **v15a + v9c** (elle işaretlenecek, 30 Kasım 23:59 UTC'den önce).
- ARAŞTIRMA 7 (15 Kasım gece, public tepe defterleri): goodpjw2008 "LM Ladder | Forecast the Board" (0.95417 = public'e uydurulmuş adım; in-sample OOF 0.95204),
  aynı defterde submission_cv.csv = "CV-led" dosya: public 0.95387, in-sample OOF 0.95258 (nested değil). kagankoral "Final-Pick Check": CV seçimi = wide stack,
  public seçimi = goodpjw CV-led dosyası; 0.95417'ye karşı uyarı (etiketli satırlarda −44±22, public +29). daoviet GP+DVAE ve megayak shallow tree
  zaten q17 akışlarında (--dv eklendi, stack değişmedi 0.95248). ADAY: v9c yerine goodpjw submission_cv.csv (indirme onayı bekleniyor; sadece test dosyası, OOF yok → anchor_replay ile ölçülebilir).
- goodpjw CV-led dosyası İNDİRİLDİ (ext/gcv/submission_cv.csv, kullanıcı onayıyla). `src/gcv_replay.py`: test'i 87 kaynak üyeye (16 q17 + wide LM stack + 70 bank)
  regresyon, R² 0.9879 → OOF replay 0.95256 (yazarın ağırlıkları in-sample seçildiği için biraz iyimser; dürüst tahmin ~0.9525). v9c dürüst 0.95241.
  Karışımlar (logit-rank): v15a .5 + gcv .5 = 0.95270 (v15a 0.95259; iyimserlik payı düşülse de ~0.9526–0.9527). Test sıra korelasyonu v15a–gcv 0.9952.
  Masaüstü s6e11_submission_v16a.csv (= v15a .5 + gcv .5). ÖNERİ: final v15a + v16a (v9c yerine). v16a public sonucu bekleniyor.
- v16a YÜKLENDİ: public 0.95367 (v15a 0.95310, v9c 0.95351). En yüksek CV (~0.9527) + en yüksek public'imiz.
  FİNAL SEÇİMİ: **v16a + v15a** (elle işaretlenecek, 30 Kasım 23:59 UTC'den önce). v9c artık seçilmiyor.
- 1. SIRA 0.95862 İNCELEMESİ (15 Kasım gece): Smart Manoj (140 gönderim) — paylaşılmış defter/tartışma yok. Sızıntı testleri: test satırı
  orijinal veride tam eşleşme 0, train'de 0, test içi kopya 0; id sırasına göre komşu etiket etkisi yok (P(fraud|önceki fraud) 0.0158 vs taban 0.0167).
  → Bilinen bir sızıntı yok; en olası açıklama yoğun public probing (60k satırlık public kısma uydurma). Dürüst CV tavanı ~0.9527 (v16a).
- İLK 3 PROFİL (15 Kasım gece): smartmanoj (1., 0.95862, 140 gönderim; geçmişi Santa/ARC optimizasyon, S6E11 defteri yok), dharunmk (2., 0.95604, 43; hiç public defter yok),
  yunseungmin0531 (3., 0.95568, 132; hiç public defter yok). Yöntem paylaşılmamış; sızıntı testlerimiz temiz → public probing en olası açıklama.
  S6E10 kanıtı (29. sıra yazısı): public 0.9622 üstündeki takımlar (public ilk 6 dahil) private'ta 0.9623–0.9624'e düştü; CV ile seçen 753.→29.
- İLK 50 TARAMASI (15 Kasım gece): 13.–49. sıraların çoğu iki public dosyanın kopyası: 0.95422 = sriram00777 "Top 10 CPU Blend" (goodpjw LM Ladder v7 +
  Vladimir Demidov/yekenot RealMLP ×2, public'e göre seçilmiş, CV yok), 0.95417 = goodpjw/alexchilton dosyası. 4.–12. (0.95426–0.95461) bunların küçük varyantları.
  Yeni aday üye: yekenot "PS|S6|E11: RealMLP · PyTabKit" (OOF 0.95008, sabit 3 epoch, dürüst) ve "RealMLP PyTorch" (OOF 0.95002); ikisinde de oof_preds.csv var.
  q17'deki yekenot_realmlp eski sürüm olabilir → indirme onayı bekleniyor.
- yekenot RealMLP İNDİRİLDİ (kullanıcı onayıyla; ext/yk_tab = PyTabKit v5 OOF 0.95008, ext/yk_torch = PyTorch v28 OOF 0.95002; torch q17'deki ile birebir aynı,
  pytabkit yeni: q17 sürümüyle korelasyon 0.986). stack_wide --yk: 0.95248 → 0.95254 (4/5 fold).
  v17a = (yk stack .25 + sam2 .25 + g12 .5) 0.95261 (v15a 0.95259); v18a = v17a .5 + gcv .5 → 0.95271 (v16a 0.95270), test korelasyonu v16a ile 0.999998.
  Masaüstü s6e11_submission_v17a.csv, s6e11_submission_v18a.csv. Pratikte v16a/v15a ile aynı; final önerisi v18a + v17a (yüklemek isteğe bağlı).
- v18a YÜKLENDİ: public 0.95369 (v16a 0.95367). En yüksek CV (0.95271) + en yüksek public. FİNAL SEÇİMİ: **v18a + v17a** (v17a yüklenmediyse v15a; elle işaretlenecek).
- SON İNCE AYAR (15 Kasım gece): stack C taraması (176 üye) 0.01 0.95248 / 0.02 0.95252 / 0.03 0.95254 / 0.05 0.95255 / 0.1 0.95255 → düz.
  Final karışım ağırlıkları nested ızgara araması (S, sam2, g12, gcv; 0.05 adım): nested 0.95271 = sabit v18a 0.95271 → kazanç YOK. v18a olduğu gibi kalıyor.
- KULLANILMAMIŞ BANKA TARAMASI (15 Kasım gece, 42 S6E11 dataset listelendi). OOF+test içeren ve bizde OLMAYANLAR (indirme onayı bekleniyor):
  amanatar/s6e11-sovereign-oof-test-and-orthogonal-vault (~50 MB kullanılacak kısım: 4 oof/test npy, "sovereign_dediluted_0952572" bağımsız stack + 2 npz),
  wguesdon/s6e11-tree-ensemble-predictions (116 MB, 8 ağaç üyesi), masayakawamata/s6e11-tabpack-cpu-starter-predictions (30 MB),
  masayakawamata/s6e11-public-stack-v10-outputs (8 MB, bağımsız stack), malyshevdanil/s6e11-cross-fitted-artifacts (58 MB, EBM vb. fold bazlı).
- 2. BANKA PARTİSİ İNDİRİLDİ (15 Kasım gece, onaylı): ext/sov (Aman sovereign vault), ext/wg (wguesdon 7 ağaç), ext/tp (TabPack 0.9440), ext/msv10 (masaya stack v10, 0.95153),
  ext/cfa (Malyshev cross-fitted 6 üye, fold'lar bizimkiyle aynı). `src/new_banks2.py` → ext/newbank2/bank.npz (17 üye), stack_wide --nb2.
  Stack +nb2: 0.95254 → 0.95251 (KÖTÜ, kullanılmadı). Bağımsız stack karışımı: v18a + sov (0.952572) 0.1–0.3 → 0.95271 (değişmedi); + msv10 → düşüyor.
  SONUÇ: bu parti katkı vermedi. v18a final adayı olarak kalıyor. Periyodik tarama (cron 9575be59, 3 saatte bir) açık.
- tarama 19:35 (15 Kasım): KAYDA DEĞER — dhananjayk2609 'S6E11 Fraud | Part 3: Final Blend' (yeni): 330 üye/35 kaynak, nested CV 0.95260 (goodpjw wide 0.95257), test korelasyonu goodpjw ile 0.9913; oof/18_wide_stack_oof.npy + _test.npy (~8 MB) paylaşılmış → bağımsız stack adayı, indirme onayı bekleniyor.
- dk stack İNDİRİLDİ (ext/dk): tek başına 0.95260, g12 ile OOF korelasyonu 0.9988 / test 0.9913. v18a + dk 0.1–0.5 → 0.95270–0.95272 (fark gürültü). v19a = v18a .75 + dk .25 (0.95272, test korelasyonu v18a ile 0.99974) Masaüstünde; isteğe bağlı. Final v18a + v17a değişmedi.
- tarama 20:36: yeni yok (zohrab 'Honest GLM-Offset + LM Stacking' nested ≤0.95257, doygunluk diyor; dataset/tartışma değişmedi).
- v17a YÜKLENDİ: public 0.95313 (v15a 0.95310). FİNAL: v18a (0.95369) + v17a (0.95313), elle işaretlenecek.
- 2s rapor 21:17: dataset/defter/tartışmada yeni kayda değer yok; LB ilk 3 aynı (0.95862/0.95604/0.95568); biz 154. (0.95369, v18a).
- tarama 21:35: yeni yok.
- tarama 22:35: yeni yok (yeni defter 'How GReaT Tokenizes Numbers: BPE-Token Target' = token TE, bizde denendi +0.00003).
- 2s rapor 23:16: yeni banka/stack yok; yeni defterler basit (pgs catboost/xgboost, BPE-token TE); LB ilk 3 aynı; biz 158. (0.95369).
- tarama 23:35: yeni yok.
- tarama 16 Kasım 00:35: yeni yok (areebbb 'Two Families, One Blend | LB 0.95421' = public dosya karışımı).
- 2s rapor 16 Kasım 01:16: yeni banka/stack yok; LB 2. Dharun MK 0.95604→0.95725 (44. gönderim, defter yok → probing); biz 161. (0.95369).
- tarama 16 Kasım 01:35: yeni yok.
- tarama 16 Kasım 02:35: yeni yok.
- tarama 16 Kasım 03:14 KAYDA DEĞER: azizdzhon/bpe-token-fraud-10-fold-oof-and-gpt-2-tokenizer (44 MB, 15 Kasım 18:14 UTC): LGB 0.95090, XGB 0.95085, Cat 0.95045, ResMLP 0.94995, TabM 0.94949, DistilGPT2 target-first LM 0.94815 (yeni LM varyantı). DİKKAT: 10-fold (seed 42) → bizim 5-fold stack'te hafif iyimserlik riski. İndirme onayı bekleniyor.
- azizdzhon bankası İNDİRİLDİ (ext/az; 10-fold seed 42 doğrulandı). DistilGPT2 LM 0.94815 (maxcorr 0.968). Stack --azlm 0.95252, --az (6 üye) 0.95250 vs 0.95254 → katkı YOK (10-fold iyimserliğine rağmen). Final v18a + v17a değişmedi.
- 2s rapor 16 Kasım 03:19: yeni banka yok; LB 1. Smart Manoj 0.95931 (150 gönderim), 2. 0.95725, 4. tine.sh 0.95499; biz 163. (0.95369).
- ARAŞTIRMA 16 Kasım 03:20: GitHub (elevenp1gff tahmin dosyası yok), Kaggle Models (yok), asteriospanoras defteri (yeni girdi yok) tarandı. Kullanılmamış defter çıktıları (OOF+test): arizalfirdaus123 open-oof (9 üye: EBM, spline GLM, RealMLP, cat/lgb/xgb TE), davutkursun what-worked (~8), zhenruiweng RealMLP ×2 (0.9488), sidhaarthshree self-trained (~6), masaya oof-stack (bağımsız stack 0.95152). Tahmini toplam ~150 MB; onay bekleniyor. Beklenen kazanç küçük (benzer GBDT/GLM'ler).
- DEFTER ÇIKTILARI (16 Kasım gece, onaylı): ext/nb3_ar (arizalfirdaus cat_te 0.95013, ebm_raw 0.94846, mlp_te 0.94983, realmlp_te 0.94972, spline_glm 0.94594), ext/nb3_zw85 (RealMLP 85 özellik 0.9488), ext/nb3_mos (masaya oof-stack 0.95152). stack --nb3: 0.95254→0.95256 (4/5). Karışım v20a 0.95271 = v18a (test korelasyonu 0.999998); + mos düşürüyor. Katkı gürültü düzeyinde; final v18a + v17a değişmedi.
- tarama 16 Kasım 03:35: yeni yok (asteriospanoras defteri yeniden adlandırılmış: 'This Score Is Not Real').
- ARAŞTIRMA 16 Kasım gece: GitHub (S6E11 ~10 depo; tahmin dosyası paylaşan yok), Deotte playground-solutions (S6E3–S6E10; yeni CPU fikri yok; S6E4 notu: 3. günden sonra CV arttı ama private ~1e-4 düştü). Yardımcı özellikler (her kolonu diğerlerinden tahmin, artık; src/aux_feats.py + src/aux_ab.py): base 0.94919 → +aux 0.94903 (−0.00016) → ZARARLI.
- GENEL ARAŞTIRMA 2 (16 Kasım): TabArena (post-hoc ensemble ana kaldıraç; RealMLP/TabM ensemble + TFM'ler; TabICLv2, xRFM, ModernNCA), AUC-maksimizasyon kayıpları (Dossi&Menardi, LibAUC), AUC'ye göre ağırlık optimizasyonu (OEDE), GReaT ile veri artırma. Hepsi ya yapıldı (stack, nested ağırlık, RealMLP/TabM/TabPFN/TabICL üyeleri) ya da S6E10 29. sırada null (xRFM, ModernNCA, TabR) ya da GPU yoğun (replica dünyalarından örnekleme). Yeni uygulanabilir fikir yok.
- tarama 16 Kasım 04:35: yeni yok.
- KUTU DIŞI FİKİR (16 Kasım): etiketsiz KOMŞU YUMUŞATMA (src/nbr_smooth.py, nbr_smooth2.py). Final tahmini (v18a logit) aynı kesin değere sahip satırların
  ortalamasına doğru çek: s' = s + λ·(grup ort. − s). İLK sürüm (tüm train+test komşu) balance'ta 0.95287 verdi ama SIZINTI (komşu OOF'u satırın etiketini görmüş modellerden).
  DÜRÜST sürüm (sadece aynı fold komşuları) + nested λ seçimi: hours_since_last_txn λ=0.1 → 0.95279 (v18a 0.95271), 4/5 fold; diğer kolonlar ≤+1e-5.
  v21a = v18a + test içinde hours yumuşatması (src/make_v21a.py), Masaüstü s6e11_submission_v21a.csv. Public sonucu bekleniyor.
- v21a YÜKLENDİ: public 0.95388 (v18a 0.95369, +0.00019). CV (dürüst nested) 0.95279. FİNAL ÖNERİSİ: v21a + v18a (yumuşatmasız yedek).
- KOMŞU YUMUŞATMA 2 (src/nbr_smooth3.py, nbr_greedy.py): sayı parçaları + açgözlü seçim (dürüst, nested λ). Adımlar: hours 0.1 → 0.95279; + balance TAM KISIM 0.1 → 0.95286 (4/5);
  + card_age 0.3 → 0.95288; + time_of_day 0.3 → 0.95289; + distance 0.05 → 0.95291; + channel 0.3 → 0.95292 (5/5). (Anahtar seçimi nested değil → 3–6. adımlar iyimser olabilir.)
  v22a = hours + balance:int (Masaüstü s6e11_submission_v22a.csv), v22b = 6 anahtar (s6e11_submission_v22b.csv). src/make_v22.py.
- v22a YÜKLENDİ: public 0.95387 (v21a 0.95388; fark gürültü). CV v22a 0.95286 en yüksek. FİNAL ÖNERİSİ: v22a + v18a (yumuşatmasız yedek).
- KUTU DIŞI 3 (src/nbr_knn.py): çok kolonlu kNN yumuşatma (rank-normalize sayısal, aynı-fold komşu, k=5/10/20) → nested λ=0, kazanç YOK; bileşen bazında (karışım öncesi) yumuşatma 0.95286 = v22 (aynı), hem önce hem sonra 0.95275 (kötü). Sinyal yalnızca KESİN DEĞER gruplarında (üreticinin token kopyalaması); benzerlik komşuluğu işe yaramıyor.
- KUTU DIŞI 4 (16 Kasım): GPT-2 BPE token grupları ile yumuşatma (src/nbr_tok.py; ilk/son/tüm token, uzunluk+ilk, ondalık token) v22 üstüne en fazla +1e-5; grup içi KESKİNLEŞTİRME (negatif λ, src/nbr_sharp.py) hiç seçilmedi. Yumuşatma ailesi tükendi: v22a (CV 0.95286, public 0.95387) en iyi.
- KUTU DIŞI 5 (src/late_te.py): son tahmine grup dolandırıcılık oranı (diğer fold etiketleri, dürüst) ekleme. Seçilen λ NEGATİF (stack bu TE'leri fazla kullanıyor): hours:int −0.1 → 0.95289 (3/5), time_of_day −0.4 → 0.95288 (4/5), distance:int → 0.95284. Kazanç +2–3e-5, 3–4/5 fold → gürültü düzeyi; kullanılmadı.
- 2s rapor 16 Kasım 05:17: yeni banka/stack yok; LB ilk 5 aynı (1. 0.95931); biz 127. (0.95388, v21a/v22a ile 163.→127.).
- YUMUŞATMA DİĞERLERİNE (src/smooth_others.py): v17a 0.95261→0.95273, v18a 0.95271→0.95286, stack 0.95254→0.95263 (hep 4/5). v23a = v17a + yumuşatma (Masaüstü). Öneri: final v22a + v23a (ikinci seçim gcv içermez; risk kaynakları farklı).
- v23a YÜKLENDİ: public 0.95332 (v17a 0.95313 → +0.00019; v18a→v22a'daki +0.00018 ile aynı → yumuşatma etkisi tutarlı). FİNAL: v22a (CV 0.95286 / 0.95387) + v23a (CV 0.95273 / 0.95332).
- KUTU DIŞI 6 (src/freq_recal.py): son puanı değer yaygınlığıyla (log sayım, etiketsiz) yeniden ayarlama, fold-dışı LR: en iyi balance_int 0.95287 (4/5, +1e-5), hepsi birlikte 0.95265 (kötü). Kazanç yok.
- tarama 16 Kasım 05:40: yeni yok (yekenot RealMLP PyTabKit yeni sürüm OOF 0.95019 vs elimizdeki 0.95008 — küçük; goodpjw LM Ladder step9 public 0.95421, submission_cv değişmemiş görünüyor).
- !!! SIZINTI BULGUSU (16 Kasım, src/stack_gm.py, gm_debug.py, smooth_clean.py): grup ortalaması özellikleriyle stack 0.96288 (sahte). Kaynak: 5-fold'a uymayan üyeler
  (10-fold vb.): s_v6_glm10, s_v6_gb_lgb/xgb, q_sadam_v6_gb_lgb/xgb, q_sameer_glm10f, s_tabpfn_50k, q_sadam_tabpfn_100k_tp3, b_lgb_raw_l4_cnt (cache/leaky_members.csv).
  Bunların OOF'u aynı fold'daki komşuların etiketini taşıyor → grup ortalaması komşu etiketlerini sızdırıyor.
  TEMİZ stack (167 üye): 0.95232 (tümü 0.95254 → bu üyeler stack CV'sini ~0.00022 şişiriyor). Temiz stack'te yumuşatma: 0.95232 → 0.95227 (−0.00005, 2/5).
  → v22a/v21a/v23a'daki CV kazancı (+0.00015) büyük olasılıkla SIZINTI. Public +0.00018/+0.00019 (aynı dönüşüm, bağımsız değil; ~2.5σ) tek dayanak.
  FİNAL REVİZYONU: v22a (yumuşatmalı, public 0.95387) + v18a (yumuşatmasız, public 0.95369, CV 0.95271) → iki senaryoya da yedek.
- PUBLIC SIZINTI TESTİ HAZIR (src/clean_vs_full.py): stack_full (176 üye, CV 0.95254) vs stack_clean (167, sızıntılı 9 üye çıkarılmış, dürüst CV 0.95232); test korelasyonu 0.999596. Masaüstü s6e11_check_stack_full.csv / s6e11_check_stack_clean.csv. Public farkı: sızıntılı üyeler testte gerçekten yardım ediyor mu?
- PUBLIC SIZINTI TESTİ SONUCU: stack_full 0.95287 vs stack_clean 0.95257 → sızıntılı 9 üye TESTTE GERÇEKTEN +0.0003 kazandırıyor (CV şişmesi ~0.00022'den fazla). CV temelli seçimlerimiz geçerli. Sıradaki test: stack_clean + yumuşatma (Masaüstü s6e11_check_stack_clean_smooth.csv) → public 0.95257'den artarsa yumuşatma testte gerçek.
- YUMUŞATMA PUBLIC TESTİ (sızıntısız taban): stack_clean 0.95257 → stack_clean+yumuşatma 0.95273 (+0.00016). Üç bağımsız-sayılabilir doğrulama: +0.00016 / +0.00018 / +0.00019.
  → Yumuşatma TESTTE GERÇEK. CV'de görünmemesinin olası nedeni: CV'de komşular yalnız aynı fold'dan (~140k satır), testte 300k satırdan → testte grup ortalaması daha isabetli.
  Final önerisi tekrar: v22a + v23a (ikisi de yumuşatmalı; v23a goodpjw dosyasına bağımlı değil). Seçim kullanıcıyla son günlerde kesinleşecek.
- İNTERNET 'SIÇRAMA' FİKİRLERİ (16 Kasım): IEEE-CIS UID + grup agregasyonu, Santander sihirli sayımlar, test-zamanı uyarlama. Bize uyarlanan: sahte müşteri kimliği (yaş+kart yaşı+tür+cihaz vb., src/nbr_uid.py) ile yumuşatma → hiçbiri v22'yi geçmedi (0.95284–0.95286). Sentetik satırlarda 'müşteri' yapısı yok; sinyal yalnızca üreticinin tekrar kullandığı kesin sayı değerlerinde.
- v24a (src/make_v24.py): v18a + yumuşatma, grup ortalaması TEST + TRAIN OOF havuzundan (~1M satır; test etiketlerine göre sızıntısız). CV ile ölçülemez; public ile karşılaştırılacak (v22a 0.95387).
- v24a YÜKLENDİ: public 0.95381 (v22a 0.95387) → train OOF komşularını katmak işe yaramadı (muhtemelen OOF/test dağılım farkı). v22a kalıyor.
- v22b (6 anahtar yumuşatma) public testine verildi; yumuşatma ailesinin son public denemesi.
- v22b YÜKLENDİ: public 0.95376 (v22a 0.95387) → ek 4 anahtar zarar; yumuşatma ailesi kapandı. Final önerisi: v22a + v23a.
- KUTU DIŞI 7 (src/test_structure.py): testte eğitimde olmayan yapı var mı? id sırası otokorelasyonu: train OOF ~+0.001, test ~+0.004 (lag 2–50; SE ~0.002 → zayıf, kullanılamaz). Grup ortalamaları train↔test korelasyonu hours 0.78, balance_int 0.63 (tutarlı). Test'e özgü kullanılabilir yapı bulunmadı.
- KUTU DIŞI 8–11 (16 Kasım): pairwise AUC (RankNet) stacker 0.95238–0.95245 (LR 0.95254); kalıntı GBDT stacker + ham özellikler 0.95250 (ağaçlar öğrenmiyor); rank-dönüşümlü stack 0.95258 ama final karışımda 0.95271=aynı; model anlaşmazlığı (std/IQR) 0.95254=aynı. Hiçbiri kazanç değil.
- tarama 16 Kasım 06:35: yeni yok.
- 5 FİKİR (src/five_ideas.py, dürüst CV): [1] kuvvet ortalaması nested 0.95271 (=v18a); [2] hiyerarşik aile stack 0.95213 (kötü); [3] etkileşimli stack 0.95252; [4] elastic net 0.95254/0.95250 (=L2); [5] medyan bileşeni 0.95270. Hiçbiri kazanç değil — birleştirme katmanı tam doymuş.
- 2s rapor 16 Kasım 07:16: yeni banka/stack yok; LB ilk 5 aynı; biz 133. (0.95388).
- tarama 16 Kasım 07:35: yeni yok.
- tarama 16 Kasım 08:35: yeni dataset yok (defter listesi yüklenmedi).
- 2s rapor 16 Kasım 09:16: yeni banka yok; LB ilk 4 aynı (5. starkhushi 0.95465); biz 133. (0.95388).
- tarama 16 Kasım 09:35: yeni yok (dhananjayk2609 Part 3 yeniden çalışıyor; bir sonraki taramada CV'ye bakılacak).
- tarama 16 Kasım 10:35: tarayıcı kontrolü yapılamadı (geçici onay hatası); bir sonraki taramada tekrar.
- 2s rapor 16 Kasım 11:17: yeni dataset malyshevdanil/s6e11-public-frontier-nov16-e1-frontier-mix20 = sadece 2 submission dosyası (OOF yok, public karışımı) → kullanılamaz. dhananjayk2609 Part 3 yeniden: nested 0.95260 (aynı). LB 5. starkhushi 0.95485; biz 138. (0.95388).
- tarama 16 Kasım 11:35: yeni yok.
- tarama 16 Kasım 12:35: yeni dataset yok (defter listesi yüklenmedi).
- λ ÖLÇEKLENMESİ (src/lam_scaling.py): CV'de komşu havuzu fold'un %25/%50/%100'ü → en iyi λ 0.05/0.10/0.10 (0.15 çok yakın), kazanç 0.95278/0.95280/0.95286 → havuz büyüdükçe hem λ hem kazanç artıyor.
  Test havuzu ~2.1× fold → v25a = v18a + yumuşatma λ=0.15 (hours, balance_int). Masaüstü s6e11_submission_v25a.csv. Public ile v22a (0.95387, λ=0.1) karşılaştırılacak.
- v25a (λ=0.15) YÜKLENDİ: public 0.95387 = v22a (λ=0.1). Oran farkı public'te görünmüyor; v22a kalıyor (CV'de seçilen değer).
- KUTU DIŞI 12 (src/near_dup.py): neredeyse-kopya satırlar. amount+balance eşleşen ikiz %3.9 (test %4.8) ama ikizin etiketi işe yaramıyor (AUC 0.506); 3+ kolon eşleşmesi ~%0.03 veya 0 → üretici satır kopyalamıyor. Kullanılamaz.
- 2s rapor 16 Kasım 13:16: alexchilton/s6e11-oof-predictions güncellenmiş (09:40 UTC); listelenen üye kimlikleri bizdekilerle aynı → yeni yok. LB ilk 5 aynı; biz 142. (0.95388).
- GÜRÜLTÜ TAVANI TESTİ (src/noise_ceiling.py): v18a OOF isotonic kalibrasyon (çapraz) → y*~Bern(p) 200 kez: simüle tavan AUC 0.95307 ± 0.00090 (5–95% 0.95165–0.95461); gözlenen 0.95271 (1σ içinde). → Model kendi olasılıklarının ima ettiği tavanla tutarlı; görünür boşluk yok. Tek seferlik etiket gürültüsünün SD'si (~0.0009) kovaladığımız kazançlardan (~0.0001) 9 kat büyük.
- tarama 16 Kasım 18:35: yeni dataset'ler sadece public submission dosyaları (malyshevdanil nov16-afterlab A/B/G/O/S.csv; asteriospanoras public-board-files) — OOF yok, kullanılamaz. Yeni yok.
- 'CORRECT' ADIMI (src/correct_step.py; grup kalıntısı y−p_cal, diğer fold'lardan, büzülmeli; karıştırılmış grup kontrolüyle): 5 anahtarın hiçbirinde β>0 seçilmedi (0.95286 = v22). Kalibre edilmiş tahmin grupları zaten doğru ortalıyor; düzeltilecek grup hatası yok.
- 2s rapor 16 Kasım 19:49: KAYDA DEĞER yeni banka dariushafshar/s6e11-gpu-oof-members (9 MB, 16 Kasım 16:08 UTC): target-first LM, digit transformer, catboost allcat (OOF+test, 'frozen folds'). İndirme onayı bekleniyor. LB ilk 5 aynı; biz 155. (0.95388).
- tarama 16 Kasım 19:49: yeni yok (dariushafshar GPU bankası için onay hâlâ bekleniyor).
- dariushafshar GPU bankası İNDİRİLDİ (ext/gx; aynı fold, sabit epoch): digit transformer 0.94419, sıfırdan target-first digit LM 0.94549, CatBoost allcat 0.94659. Stack --gx: 0.95254 → 0.95253 (katkı yok).
- tarama 16 Kasım 22:35: yeni yok.
- tarama 16 Kasım 22:35: amanatar/s6e11-sovereign-095423-simplex-and-oof-vault (48 MB npz; public 0.95423'e ayarlı 3-köşe simplex karışımı) — önceki Aman kasası katkı vermemişti, public-ayarlı → atlandı. asteriospanoras public-board-files güncellemesi (sadece submission). Kayda değer yok.
- 2s rapor 16 Kasım 23:16: yeni banka yok (son 2 saatte: Aman simplex kasası public-ayarlı, atlandı); LB ilk 5 aynı; biz 158. (0.95388).
- tarama 16 Kasım 23:35: yeni yok.
- v26a (src/make_v26.py): v18a .7 + dk .15 + sov .15, sonra v22 yumuşatması. Karışım CV 0.95272 (v18a 0.95271, 4/5). Test'te dk daha bağımsız (test korelasyonu 0.9958 vs OOF 0.9981) → risk dağıtımı. v26a–v22a korelasyonu 0.99987. Masaüstü s6e11_submission_v26a.csv; final ikinci seçim adayı (v23a alternatifi).
- v26a YÜKLENDİ: public 0.95373 (v22a 0.95387, −0.00014). Ek bağımsız stack'ler public'te yardım etmedi; final önerisi v22a + v23a değişmedi.
- İKİNCİ SEÇİM SİMÜLASYONU (src/pick_sim.py, 500×240k OOF örneği): pick1=v18 tipi; hiçbir ikinci aday E[max]'ı >+0.000006 artırmıyor, P(ikinci>birinci) ≤%13. → Örnekleme şansına karşı ikinci seçim önemsiz; ikinci seçim yalnızca YÖNTEM riskine (gcv iyimserliği, yumuşatma) karşı sigorta. v22a + v23a (gcv'siz) mantıklı.
- GENEL ML ARAŞTIRMASI 3 + ETİKET TEMİZLEME (src/label_clean.py; confident-learning tarzı, stack OOF sırasına göre şüpheli %1–3 satırın ağırlığı 0.2–0.3): düz LGBM 0.94919 → 0.94956/0.94965 (5/5) AMA stack üyesi olarak 0.95254 → 0.95254 (kontrol ile aynı) → kazanç stack bilgisinin damıtılmasıydı, yeni bilgi yok. Model soups/distillation bizim yapıya uygulanamaz.
- tarama 17 Kasım 00:42: yeni yok.
- 2s rapor 17 Kasım 01:16: yeni banka yok; LB ilk 5 aynı; biz 158. (0.95388).
- tarama 17 Kasım 01:35: yeni yok.
- tarama 17 Kasım 02:35: yeni yok.
- 2s rapor 17 Kasım 03:16: yeni banka yok; LB 1. 0.95955 (157 gönderim), 2. 0.95837 (64) — probing sürüyor; biz 159. (0.95388).
- tarama 17 Kasım 03:35: yeni yok.
- ANAHTAR ÖLÇEKLEME TARAMASI (src/key_scaling.py; v22 üstüne, havuz %25/%50/%100, 2.1×'e uzatma): en iyi tahmini test kazançları distance +1.8e-5, card_age +1.4e-5, time_of_day +0.8e-5; diğer 9 anahtar 0. Hepsi gürültü düzeyinde ve v22b public'te zarar vermişti → yeni dosya yapılmadı. Hours ve balance_int dışında yumuşatmaya uygun anahtar yok.
- ÇOK ADIMLI YAYILIM (src/multihop.py; Correct&Smooth/label propagation tarzı, hours+balance_int birleşik graf, PPR iterasyonu): T=1 ile T=15 aynı → çok adım bilgi taşımıyor; en iyi +3.5e-5 (v22 üstü, cap3 a0.3) = tek adımın yeniden ağırlıklandırması, gürültü. SIFIR.
- TEST-ZAMANI KENDİNİ DAMITMA (src/distill_tt.py / distill_clean.py; etiketsiz, fold içinde çapraz-fit LGBM öğrenci X→v22 logit, karışım b): tam stack'te CV +12.4e-5 (b0.2) AMA sızıntısız stack'te +2.1e-5 (2/5), b0.2'de -1.6e-5 → kazanç sızıntılı 10-fold üyelerin komşu etiketlerini öğrenciye taşımasıydı. SIFIR, dosya yapılmadı.
- tarama 17 Kasım 04:36: yeni yok (shivamgravity pgs-glm-digit-te-boost 3 defter ~0.9506 tekil, mevcut TE/GLM bilgisiyle aynı; LB ilk 3 değişmedi).
- 2s rapor 17 Kasım 05:16: yeni banka/defter/tartışma yok; LB ilk 3 aynı (0.95955/0.95837/0.95568), biz 159. (0.95388). Son 2 saatte multihop + test-zamanı damıtma denendi, ikisi de sıfır.
- tarama 17 Kasım 05:35: yeni yok.
- tarama 17 Kasım 06:35: yeni yok.
- KUTU DIŞI 17 Kasım (src/rare_smooth.py, clean_pool.py; TEMİZ stack = dürüst CV): (a) nadir/yaygın grup ağırlıkları, 5 anahtar → hepsi -6..+1e-5, sıfır. Gruplar büyük (hours medyan 156), "kopya" değil, ayrık değerler.
  (b) train/test değer frekansı aşırı yayılımı = rastgele bölme ile aynı (1.00 vs 0.98) → test'e özgü yapı yok. (c) temiz stack'te yumuşatma kazancı havuzla artıyor (λ0.1: -14/-10/-5.6e-5 @%25/50/100) → test (2.1×) için tahmin ≈ -1e-5 (λ0.1), ≈ +1e-5 (λ0.05).
  (d) 60k'lık rastgele alt kümede (public boyu) yumuşatma farkının sd'si 14.5e-5 → public'teki +16..+19e-5 ≈ 1σ, üç gözlem aynı satırlar/aynı dönüşüm olduğu için tek gözlem sayılır.
  SONUÇ: yumuşatmanın gerçek (private) kazancı büyük olasılıkla ~0 (ne zarar ne yarar). Public 1e-4 düzeyinde gürültülü → karar CV ile. Final önerisi: v22a + v18a (iki senaryoya yedek); v23a (v17 tabanı, public -0.00056 ≈ 4σ) zayıf.
- 2s rapor 17 Kasım 07:16: yeni banka/defter/tartışma yok; LB 1. 0.95960, ALTUNOK 7.→4. (0.95539, 21 gönderim), yeni 8. Lebxgue 0.95454; final önerisi v22a + v18a (temiz-CV/gürültü analizi).
- BANKA SİSTEMLERİ + GENEL ML ARAŞTIRMASI (17 Kasım, src/bank_ideas.py, TEMİZ stack 2. aşama LR): bankaların ana gücü kimlik/zaman bazlı ağ toplamları (kart/cihaz/terminal hızı, geçmiş risk penceresi, varlık grafı) — bizim veride kimlik/zaman yok, uygulanamaz.
  Uygulanabilenler: IsolationForest anomali skoru (tek başına AUC 0.737) -29.6e-5 (0/5); davranış sapması (tutar/bakiye, tutar vs kategori medyanı) -0.7..-1.0e-5; bölümlenmiş kalibrasyon (arXiv 2202.04837, kategori başına Platt) -2..-10e-5. HEPSİ SIFIR/ZARARLI.
- AZ GÖNDERİMLİ YÜKSEKLER (17 Kasım): ALTUNOK 0.95539/21 gönderim (S6E9 17.lik, tek public defteri o), Lebxgue 0.95454/25, Grimm 0.95442/24, Prem Raga 0.95439/20 — hiçbirinin S6E11 public defteri/dataset'i yok; yöntem görünmüyor. Kimse CV>0.9528 göstermiyor.
- GİZLİ SİNYAL ARAYIŞI (17 Kasım, kullanıcı: "bilmediğimiz bir şey var"): (a) 60k public alt kümede iki farklı ama eşit güçlü modelin farkı sd 0.00024–0.00039 → ALTUNOK'un public kümesinden (0.9543) +0.0011 farkı ≈3σ, bizden +0.0015 ≈4σ: şansla açıklanması zor.
  (b) ALTUNOK S6E9 17.lik defteri: orijinal verinin etiket "tarifi"ni tersine mühendislik + GPT-2 token × bağlam log-odds LR + pseudo-label'lı TE (2. tur) + 4 deterministik kural.
  (c) src/recipe.py: orijinal 20k'da LR > LGBM (0.943 vs 0.930) → etiket doğrusal-lojistik tarif. Tarif skoru sentetik train'de AUC 0.9257; temiz stack'e katkı +0.0e-5 → stack zaten içeriyor.
  (d) DavutKursun tartışması (759313): nested CV 0.95213, yeni bilgi yok. Sıradaki aday: pseudo-label'lı TE (test satırlarını tahmin olasılıklarıyla TE istatistiğine katmak).
- PSEUDO-LABEL'LI TE (17 Kasım, src/pl_te.py; ALTUNOK S6E9 fikri; düz LGBM 4 yaprak + te3 anahtarları TE; havuz = val fold + test, yumuşak etiket ağırlığı w, satırın kendi etiketi çıkarılmış;
  dürüst sürüm: train satırlarının TE'sindeki havuz etiketleri o satırları görmemiş iç-fold ham LGBM'den, pseudo-label AUC 0.945):
  fold0 w0.5 -26.8e-5, w1.0 -35.6e-5; fold0+1 w0.1 -23.7e-5, w0.2 -39.3e-5 (ilk sızıntılı-uyumsuz sürüm -61.8e-5). HEPSİ ZARARLI → yumuşak etiketler TE'nin saf etiket bilgisini sulandırıyor. Bırakıldı.
- tarama 17 Kasım 07:37: yeni yok.
- TOKEN × BAĞLAM LR (17 Kasım, src/tokctx.py; ALTUNOK S6E9 fikri 3): 18 GPT-2 token anahtarı (tk1/tk12/ondalık token) × 15 bağlam sütunu = 288 hücre, fold içi log-odds TE + L2 LR: tek başına OOF 0.94247, temiz stack ile korelasyon 0.922, temiz stack'e katkı -0.2e-5 (1/5). SIFIR.
- KESİN KURALLAR (src/rules.py; fikir 4): fold-dürüst karar ağacı yaprağı (derinlik 6–10) — saf (fraud oranı 0 veya ≥0.9) büyük bölge YOK; "sıfır" yapraklarda bile dışarıda dolandırıcılık var, zorlamak -77..-355e-5. Bu veride deterministik kural yok (etiket gürültülü Bernoulli).
  → ALTUNOK'un S6E9 reçetesinin 4 parçası da bizde sıfır/zararlı.
- ÖĞRENME EĞRİSİ + TAM-VERİ YENİDEN EĞİTİM (17 Kasım, src/learn_curve.py, refit_test.py; düz LGBM+TE):
  (a) train payı %25/50/75/100 → fold0 0.94246/0.94708/0.94818/0.94842, fold1 0.94530/0.94831/0.94892/0.94998 → veri arttıkça hâlâ artıyor (%75→%100: +25..+106e-5).
  (b) 140k holdout: 5 fold-model ortalaması 0.94893/0.95080, tek tam-veri modeli 0.94842/0.95045 (−35..−51e-5), ikisinin karışımı 0.94901/0.95098 (+8..+18e-5).
  ÖNEMLİ: fold ortalaması görülmemiş veride tek fold-modelinden ~+0.0011 iyi → test tahminleri OOF'tan sistematik olarak iyi; public 0.95387 vs CV 0.95286 farkını açıklıyor (herkes için aynı, gizli avantaj değil).
  Kaldıraç (küçük): kendi üyelerimizin test tahminine tam-veri modeli eklemek / daha çok fold (10–20) → üye düzeyinde ~+1e-4. 10-fold üyelerin public'te yardım etmesi de buna uyuyor. TabPFN-3.5 (Eylül 2026, 1M satır) S6E10'da TFM'ler +1.4e-4 vermişti; lisans/HF erişimi gerekir.
- TAM-VERİ TEST TAHMİNİ PLANI İPTAL (17 Kasım): stack ağırlıkları (C=0.03, standart) — en büyükler banka üyeleri (gpt2 .29, s_v6_gb_xgb .27, mlm .27, g26 .25, s_v6_gb_lgb .23, yk_tab .20); kendi o_/o3_ üyelerimiz -0.15..+0.06. Kendi üyelerin test tahminini ~+1e-4 iyileştirmek stack'e ~1e-5 yansır → değmez. Ağır üyeler (LM'ler) yeniden eğitilemez.
- PUBLIC DEFTER TARAMASI 17 Kasım 07:48: YENİ ÜYE adayı mikhailnaumov 'Credit Card Fraud | XGB' (tek XGB, OOF 0.95013, aynı fold'lar StratifiedKFold 5/42, orijinal veri + FeatureEncoder; çıktı XGB2_12_oof.npy + _test.npy ~8MB; kaynak dataset s26e11-models gizli). İndirme onayı bekleniyor. Diğer yeniler (145 OOF Pairs 0.95246, Seed and Fold Averaging, FraudLab, Deep EDA 0.951) yeni bilgi değil.
- NAUMOV XGB2_12 İNDİRİLDİ (kullanıcı onayıyla; ext/naumov, 8MB): OOF 0.95010 (fold 0.949/0.951/0.955/0.951/0.945), sızıntı testi temiz, mevcut üyelerle korelasyon 0.991 (c_lgb_c, s_v4_lgb_h10). Stack'e katkı: tam 0.95254→0.95253 (-0.1e-5), temiz 0.95232→0.95232. SIFIR, eklenmedi.
- DISCUSSION + MODELS TARAMASI (17 Kasım): 20 konu tarandı. Yeni okunanlar: 759450 Zöhrab Ahundov "One LM beat 38 trees" (dürüst nested OOF 0.95257 = WideLM 201 üye; "dürüst tavan ~0.9526, public duvar ~0.9539 probing/ladder"; tek LM +64 puan, 38 ağaç +17), 754866 (channel×device tutarsızlığı; orijinal veride de var, sinyal zayıf %1.2–2.1), 759058/759246 (içeriksiz). Models sekmesi: sadece rajibbahar ham-sütun LightGBM (zayıf); GPT-2/TabPFN S6E11 modeli yok. YENİ BİLGİ YOK; bizim CV 0.95271–0.95286 dürüst tavanın üstünde.
- ÖNDEKİLERİN GEÇMİŞİ (17 Kasım, S6E9/S6E10 public vs private ilk 50):
  S6E10: public 1–6 = nammovuivui 0.96473, Masaya Kawamata 0.96451 (238 gönderim), ALTUNOK 0.96446 (165), Token it easy, Gray Robertson (193), Aurrog → private ilk 50'de YOK (ALTUNOK private 58., 0.96239). Private 1. Chris Deotte public 7. idi. Public tepe dürüst private tepeden +0.0016.
  S6E9: Team Alicia public 0.94945 (diğerlerinden +0.0024) → private 2.; ALTUNOK'un takımı "Team A.Ş" (231 gönderim) public 4. → private 17.; Chris Deotte public 3. → private 1.
  SONUÇ: public'te kümenin +0.001..+0.004 üstündekiler çoğunlukla public'e uydurma (çok gönderimle probing); private'ta düşüyorlar. ALTUNOK bu yarışmada da muhtemelen aynı (S6E10'da 165 gönderimle public 3. → private 58.). Bizim için strateji değişmez: dürüst CV.
- TabPFN-3.5 (17 Kasım): HF Prior-Labs/tabpfn_3_5 kapalı değil (gated=False). Dosyalar: tam 876MB, fast 334MB. Lisans: ticari olmayan; Kaggle gibi yarışmalar açıkça serbest, AMA indirme = lisansı kabul + 'tüketici değil, mesleki amaçla' beyanı (BGB §13/14). Kullanıcı onayı bekleniyor.
- TabPFN-3.5-fast (17 Kasım, kullanıcı lisansı kabul etti; ~/Library/Caches/tabpfn, 334MB; src/tabpfn35_fold0.py): fold0, 20k bağlam + 6 fold-içi TE sütunu, MPS ~120 satır/s: AUC 0.93990, temiz stack ile korelasyon 0.919, fold0 iç-CV katkı 0.95137→0.95137 (-0.8e-5). SIFIR (TabICL gibi). 40k bağlam Mac'te bellek taşırdı.
- LimiX-2 (1.6GB) kullanıcı kararıyla ATLANDI. GPT-2 target-anywhere (24 epoch) / medium: GPU kotasına sığmaz (1 epoch 2 fold ≈ 9 saat) → yapılmıyor. S6E10 taktikleri tükendi. Final önerisi: v22a + v18a.
- tarama 17 Kasım 08:35: yeni yok (malyshevdanil nov17-public-directions = 5 public test CSV, OOF yok; 'Fraud Signal Lab GPT-2+GLM Fusion' 0.95431 ve 'Part 1-3 Final Blend' public karışımları).
- KUTU DIŞI (17 Kasım, ham metin + üretici halüsinasyonu): (a) sayıların yazım biçimi (99.9 vs 99.99 vb.) değerin kendisiyle belirleniyor (pandas float yazımı) → ek bilgi yok; etiket sadece "0.0"/"1.0". (b) TÜM train değerleri orijinal aralığın içinde (13 sayısal sütunun hiçbirinde aralık dışı yok).
  (c) src/halluc.py: orijinalde hiç geçmeyen değer sayısı (satırların %18'inde ≥1; fraud 1.64%→3.2% artıyor) ve orijinalde olmayan kategori/int çifti (76 satır, fraud %17–100) → temiz stack 2. aşama: -4.0e-5, -8.0e-5, birlikte -11.2e-5. SIFIR/ZARARLI (stack bunları zaten görüyor).
- 2s rapor 17 Kasım 09:16: yeni OOF banka/stack yok (malyshevdanil nov17 = public test CSV'leri); LB ilk 8 aynı, odie7710 yeni 9. (0.95448), Ravi R. 16. (0.95435); biz 167. (0.95388). Final önerisi v22a + v18a.
- tarama 17 Kasım 09:52: yeni yok (yekenot RealMLP PyTabKit yeni sürüm OOF 0.95027 vs elimizdeki yk_tab 0.95008 — küçük güncelleme; LM Ladder 0.95432 public).
- tarama 17 Kasım 10:47: yeni yok.
- tarama 17 Kasım 18:35: alexchilton/s6e11-oof-predictions güncellendi (09:15 UTC): 3 YENİ üye (3d3b857be7461ed5, a275566d38126d4f, f9c597c5e452c78b; her biri OOF 5.6MB + test 2.4MB ≈ 24MB toplam + manifest), 336839113ad09b30 kaldırılmış. İndirme onayı bekleniyor.
- ALEXCHILTON 3 YENİ ÜYE İNDİRİLDİ (kullanıcı onayıyla, ext/alex_new, 24MB): 3d3b857be7461ed5 = LGBM 4 yaprak, ortak GLM'den boost, tam refit (OOF 0.95054, mevcutla korelasyon 0.999); a275566d38126d4f = CatBoost tuned (0.94741, 0.995); f9c597c5e452c78b = LGBM rakam + GPT-2 token (0.94959, 0.996). Sızıntı testi temiz. Stack: tam 0.95254→0.95254 (+0.2e-5), temiz 0.95232→0.95233 (+0.9e-5, 4/5). Gürültü düzeyi → eklenmedi.
- v27a (src/make_v27.py): stack + alexchilton 3 yeni üye (stack CV 0.95254, test sıra korelasyonu 0.999995) → v18 karışımı (CV 0.95271) + v22 yumuşatma. v22a ile Spearman ≈1.0 (fark çok küçük). Kullanıcı isteğiyle yüklenecek: Masaüstü s6e11_submission_v27a.csv.
- v27a YÜKLENDİ: public 0.95387 = v22a (beklendiği gibi; 3 yeni alexchilton üyesi etkisiz). Final önerisi değişmedi: v22a + v18a (v27a eşdeğer yedek).
- 2s rapor 17 Kasım 19:16: yeni OOF banka yok (asteriospanoras board-files güncel = 14 public test CSV, goodpjw boardmodel 0.95442 dahil; OOF yok). LB: 강북구집돌이 0.95568→0.95648 (152), yeni 0.95447 kümesi (NUDTDMCYX, TeamWLC, h sen 3 gönderim...) = yeni public karışım; ilk 2 aynı. v27a public 0.95387 = v22a.
- tarama 17 Kasım 19:18: asteriospanoras 'LB 0.95447 Top Public, Fully Explained' v17: 0.95447 = goodpjw Board Model adımının 1.5 katı, saf public-board uydurması (CV desteği yok); yazarın OOF analizi: board-uydurma 0.95417 dosyası private'ta CV-led dosyadan (public 0.95387) ~78 puan aşağı bekleniyor. Yeni OOF yok.
- tarama 17 Kasım 19:35: yeni yok.
- 17 Kasım 20:05: src/three_ideas.py (GAM stacker / üye-uzayı kNN / zor-örnek ağırlık) arka planda; ara sonuç GAM top10 +2.0e-5 (3/5), top25 +6.7e-5 (3/5). Bittikten sonra src/gam_followup.py otomatik başlar → cache/gam_followup.log (temiz stack kontrolü + top 50/80). caffeinate ile Mac uyanık tutuluyor.
- ÜÇ STACK FİKRİ SONUCU (src/three_ideas.py, tam stack 0.95254): (1) GAM spline stacker top10 +2.0e-5 (3/5), top25 +6.7e-5 (3/5) → takip testi çalışıyor; (2) üye-profili uzayında kNN (PCA12) k50 +0.7e-5 (5/5), k300 +0.1e-5 → sıfır; (3) zor-örnek ağırlıklı stacker x2/x5 → -1.0/-3.2/-16.7e-5 → zararlı.
- tarama 17 Kasım 21:50: atlandı (tarayıcı izin kontrolü geçici olarak yanıt vermedi).
- 2s rapor 17 Kasım 23:09: Kaggle taraması yapılamadı (tarayıcı paneli gizli/yanıtsız, izin kontrolü zaman aşımı). GAM takip: temiz stack top25/50/80 C0.03 -0.8/-1.2/-3.1e-5, top50 C0.01 +2.9e-5 (4/5, bir fold -26); tam top50 +3.6e-5 (3/5) → gürültü düzeyi. Final önerisi v22a + v18a.
- tarama 17 Kasım 23:25: atlandı (tarayıcı paneli gizli, istek zaman aşımı).
- 2s rapor 17 Kasım 23:31: dataset listesi değişmedi (son güncelleme 14:23 UTC asteriospanoras); Code/Discussion/LB okunamadı (panel gizli). GAM takip testi sürüyor, sonuçlar gürültü düzeyi. Final önerisi v22a + v18a.
- GAM TAKİP SONUCU (src/gam_followup.py, 3.5 saat sonra son 2 adım beklenmeden durduruldu): temiz stack top25/50/80 -0.8/-1.2/-3.1e-5 (2/5), top50 C0.01 +2.9e-5 (4/5 ama bir fold -26e-5); tam stack top50 +3.6e-5 (3/5). Fold farkları ±25e-5 → GÜRÜLTÜ. Spline stacker kullanılmadı. Final önerisi değişmedi: v22a + v18a.
- tarama 17 Kasım 23:35: yeni yok (dataset listesi aynı; Code listesi panel gizli olduğu için okunamadı).
- DÖRT FİKİR (src/four_ideas.py, TEMİZ stack 0.95232): A) orijinal veride kNN fraud oranı (k10 AUC 0.60, k100 0.78) -2.0/-0.7e-5; B) bilateral (skor-benzerliği ağırlıklı) yumuşatma -2.7..0e-5; C) LM üyelerine daha az L2 cezası x2/x4 +0.2/+1.1e-5 (2–3/5); D) rastgele-altuzay stacker (20×%50) -3.3e-5. HEPSİ GÜRÜLTÜ/SIFIR.
- tarama 18 Kasım 00:35: yeni yok (dataset listesi aynı).
- 2s rapor 18 Kasım 01:16: yeni banka/stack yok (dataset listesi 17 Kasım 14:23'ten beri aynı). LB: ilk 3 aynı; ALTUNOK 0.95539→0.95547 (26 gönderim), 'gold' 0.95479 7. (156 gönderim); 0.95447–0.95449 public-karışım kümesi büyüyor. Final önerisi v22a + v18a.
- tarama 18 Kasım 01:35: yeni yok.
- BEŞ STACKER FİKRİ (src/five_stack_ideas.py, TEMİZ 0.95232): çoklu-C ortalaması +1.4e-5 (4/5); YUMUŞAK ETİKET e=0.1 +3.8e-5 (5/5), e=0.3 +10.9e-5 (5/5) — AMA hedefteki p eğitim satırları için skorlanan fold'u görmüş stack'ten → SIZINTI şüphesi, dürüst sürüm (src/ls_honest.py, iç-OOF hedefler) çalışıyor; PCA-whiten -9.4e-5; fold-ortalama stacker -0.2e-5; winsorize -0.7e-5.
- YUMUŞAK ETİKET DÜRÜST SÜRÜM (src/ls_honest.py, iç-OOF hedefler): e=0.3 -0.3e-5 (2/5), e=0.5 -0.9e-5 (1/5) → ilk +10.9e-5 tamamen SIZINTIYDI. Bu turun 5 fikri: hepsi sıfır.
- 2s rapor 18 Kasım 03:16: YENİ BANKA busyaprime/s6e11-33-own-members (18 Kasım 00:04 UTC; '52 model, ortak 5-fold'; oof.npy 146MB + test.npy 62MB + tabm 4MB + manifest ≈ 212MB; sahibi Akmal Xodarev/Busya PRIME LB 10. 0.95465). İndirme onayı bekleniyor. LB: Smart Manoj 0.96002, Dharun 0.95884, ALTUNOK 0.95608 (4.), srikalyan 0.95562 (5.).
- tarama 18 Kasım 03:35: yeni yok (busyaprime bankası için kullanıcı onayı hâlâ bekleniyor).
- BUSYAPRIME BANKASI İNDİRİLDİ (kullanıcı onayıyla, ext/busya, 212MB; 52 üye + TabM; en iyi tek OOF 0.95109 lgb_g2_plaininit_l4): 53 üyenin HİÇBİRİ sızıntılı değil (grup-ortalama sıçraması ≤1e-5). Stack'e katkı: TEMİZ 0.95232→0.95238 (+6.0e-5, 5/5), TAM 0.95254→0.95259 (+5.9e-5, 5/5) — haftalardır en tutarlı dürüst kazanç. v28 (src/make_v28.py) hazırlanıyor.
- v28 (src/make_v28.py): stack+busya 229 üye CV 0.95259; v18 ağırlıkları karışım 0.95272 (v18a 0.95271). Ağırlık ızgarası tam stack ile 0.5/0/0/0.5 nested 0.95275 ama TEMİZ stack+busya ile nested 0.95269 < sabit 0.95272 → yeni ağırlıklar sızıntı şişmesinden; v28wa KULLANILMAYACAK. v28a = v18 ağırlıkları + v22 yumuşatma (v22a ile Spearman 0.999991). Masaüstü s6e11_submission_v28a.csv.
- v28a YÜKLENDİ: public 0.95388 (v22a 0.95387, v27a 0.95387). CV 0.95272 + yumuşatma. FİNAL ÖNERİSİ GÜNCELLENDİ: v28a + v18a (v28a = v22a'nın busyaprime bankalı hâli; en yüksek CV ve eşit-en yüksek public).
- 18 Kasım: LB'de 200'lere düştük; yeni küme 0.95482–0.95489 = goodpjw 'Board Model + RealMLP' (busyaprime TabM adımı public +0.00027, yekenot RealMLP v15 farkı; son adım F nested -11.7 0/5 = board uydurma). src/mix5.py: TabM/busya-stack'i karışıma ayrı bileşen yapmak → ağırlık 0, nested kazanç yalnız stack ağırlığının artmasından (tam stack sızıntı şişmesi) → değişiklik yok. Sıradaki: yekenot RealMLP PyTabKit yeni sürüm (OOF 0.95031 vs elimizdeki 0.95008) indirme onayı.
- yekenot RealMLP PyTabKit yeni sürüm İNDİRİLDİ (ext/yk_tab_v16, 28MB; OOF 0.95031, eski yk_tab ile korelasyon 0.998, sızıntı yok). v28 stack'te: yerine koy -0.4e-5 (temiz) / ekle +0.2e-5 → SIFIR. Public'teki RealMLP adımı bizim stack'te zaten olan bilgi. Final: v28a + v18a.
- 18 Kasım: kullanıcı 'puanı artırmak zorundayız'. Öneri: ikinci seçim olarak public-en-iyi + CV destekli dosya (goodpjw Board Model step D 0.95482, nested +7.8e-5 5/5; step E 0.95487, OOF +6.7e-5 4/5; çıktılar submission_step_d/e.csv, cv_led, ~8.5MB her biri) ve v28a ile karışım. İndirme onayı bekleniyor.
- v29 (src/make_v29.py; goodpjw board step D/E/cv_led indirildi ext/gboard): v28n ile Spearman stepD 0.9935, stepE 0.9938, cv_led 0.9948 (belirgin farklı). v29b = smooth(0.5 L(v28n) + 0.5 L(stepE)); v29e = smooth(L(stepE)); v29a/v29d stepD varyantları. Masaüstü v29b, v29e yüklenecek (public stepE 0.95487 referans).
- v29e YÜKLENDİ: public 0.95495 (step E 0.95487 + yumuşatma → +0.00008); v29b (v28n+stepE yarı yarıya + yumuşatma): 0.95463. Final önerisi: v28a (CV, 0.95388) + v29e (public-en iyi, 0.95495).
- v30 (src/make_v30.py): v30a = smooth(0.15 L(v28n) + 0.85 L(stepE)); v30b = stepE + yumuşatma λ0.15. Masaüstü; yüklenecek (v29e 0.95495 referans).
- v30a public 0.95490 (%15 bizim stack + stepE), v30b 0.95489 (λ0.15) — ikisi de v29e 0.95495'ten düşük. v29e kalıyor. Final: v28a (CV) + v29e (public en iyi).
- İKİ YOLLU GELİŞTİRME (18 Kasım): PUBLIC yolu src/make_v31.py: v31a = stepD+yumuşatma, v31b = smooth(0.5 stepE + 0.5 cv_led), v31c = v29e + distance λ0.05 (Masaüstü, yüklenecek; ref v29e 0.95495). CV yolu src/cv_track.py arka planda: C1 alex3+RealMLP yeni, C2 stacker C 0.015/0.02/0.05, C3 busya aile filtresi.
- v31c YÜKLENDİ: public 0.95496 (v29e 0.95495 + distance λ0.05 → +0.00001, gürültü düzeyi ama yön doğru). v31a/v31b yüklenmedi. Public yolunda en iyi: v31c.
- v32a (src/make_v32.py): v28 stack + alex 3 yeni + RealMLP yeni (233 üye) stack CV 0.95260 (v28 0.95259), v18 ağırlıkları karışım 0.95272, + v22 yumuşatma. Masaüstü s6e11_submission_v32a.csv (CV yolu adayı).
- tarama 18 Kasım 18:35: YENİ: (1) kirderf/s6e11-busya124-pair = bağımsız nested stack OOF + test (11.4MB); (2) megayak/s6e11-realmlp-member = RealMLP OOF+test (4MB); (3) alexchilton 1 yeni üye 5c81dd1f0c458e52 (8MB). Toplam ~24MB, indirme onayı bekleniyor.
- v32a YÜKLENDİ: public 0.95388 (= v28a). İndirildi: ext/kirderf (bağımsız nested stack OOF+test), ext/megayak_mlp (RealMLP 8 seed, sıra ortalaması, son epoch), ext/alex_new2 (5c81dd1f0c458e52 = CatBoost tuned v33, OOF 0.94759).
- ÜÇ YENİ KAYNAK SONUCU (src/add_three.py): kirderf bağımsız stack OOF 0.95211 (bizim stack ile corr 0.995), karışıma eklenince 0.125/0.25 ağırlıkta -1.7/-4.8e-5, grid kirderf'e 0 ağırlık veriyor (nested +3e-5 yalnızca stack ağırlığının artmasından = bilinen sızıntı şişmesi); megayak RealMLP (0.95017) + alex CatBoost v33 (0.94759) stack'e +0.3e-5 temiz / -0.2e-5 tam. HEPSİ SIFIR, sızıntı yok. Final değişmedi.
- İKİ YOL TUR 2 (src/make_v33.py): public v33a = 0.5 stepD + 0.5 stepE (v31c tarifi), v33b = v31c + card_age λ0.05 (v31c ile Spearman 0.999999 → pratikte aynı), v33c = 0.9 stepE + 0.1 kirderf (v31c tarifi); CV yolu dosyası v32c = v32a + distance λ0.05. CV fikirleri src/cv_track2.py arka planda (C1 LR meta-blender 5 bileşen, C2 busya-stack özelliği, C3 kirderf özelliği).
- v33c YÜKLENDİ: public 0.95491 (v31c 0.95496'dan düşük; %10 kirderf zarar). v31c public yolunda en iyi kalıyor.
- v33a YÜKLENDİ: public 0.95494 (stepD+stepE ortalaması; v31c 0.95496'ya 2 puan yakın, private için daha dengeli aday).
- CV YOLU TUR 2 (src/cv_track2.py): C1 LR meta-blender 5 bileşen C0.01 -3.4e-5, C1.0 +0.2e-5; C2 busya-stack tek özellik +0.2e-5 (4/5, temiz ve tam); C3 kirderf özelliği -0.3/0.0e-5. HEPSİ SIFIR. CV yolu v32a/v28a'da doymuş. FİNAL ADAYLARI: CV = v32a (0.95388), public = v33a (0.95494, stepD+E) veya v31c (0.95496).
- GLM-START ÜYE (src/glm_start.py; bizim te3 anahtarlarıyla GLM → 4 yapraklı LGBM init_score, dürüst iç-OOF): OOF 0.95058 (GLM 0.9502 → +0.0004), stack üyeleriyle korelasyon 0.996, busya ile 0.993. Stack katkısı temiz/tam +0.1e-5 (4/5) → SIFIR. Son yükleme hakkı önerisi: v32c (v32a + mesafe yumuşatması) — CV dosyasında mesafe anahtarını doğrulamak için.
- Son günlük yükleme hakkı v32c için ayrıldı (kullanıcı onayı); skor bekleniyor (ref v32a 0.95388).
- v32c YÜKLENDİ: public 0.95389 (v32a 0.95388 → +0.00001; mesafe anahtarı iki tabanda da +1). FİNAL ÖNERİSİ: CV yolu v32c (CV 0.95272 mix + yumuşatma hours/balance/distance), public yolu v33a (0.95494, stepD+E) [alternatif v31c 0.95496].
- 18 Kasım: KENDİ BANKAMIZ (src/own_bank.py) arka planda: 12 GLM-start varyantı (TE yumuşatma 20–500, yaprak 3–6, sütun örnekleme, GLM C, tohum) + glmstart → toplu stack testi. Gerekçe: busya'nın 53 benzer üyesi tek tek ~0 ama birlikte +6e-5 verdi.
- 2s rapor 18 Kasım 19:16: yeni dataset yok (son: kirderf 14:49 UTC, işlendi). LB: biz 10.'yuz (0.95496, v31c); ilk 9 aynı (Smart Manoj 0.96003, Dharun 0.95884, 강북구집돌이 0.95737, ALTUNOK 0.95608). Kendi bankamız (12 GLM-start varyantı) arka planda. Final önerisi: v32c (CV) + v33a (public).
- KENDİ BANKAMIZ SONUCU (src/own_bank.py): 12 GLM-start varyantı OOF 0.9504–0.9507 (en iyi TE yumuşatma 30: 0.95071); 13 üye birlikte stack: temiz -1.1e-5 (2/5), tam -0.9e-5 (2/5) → ZARARLI. busya'nın toplu kazancını tekrarlayamadık (onların bilgisi bizim anahtarlardan farklı). CV yolu v32c'de kalıyor.
- tarama 18 Kasım 19:35: yeni yok.
- kontrol 18 Kasım 19:57: cartoonistbeard 'Single XGB CV 0.9511' (oof.npy var) — erken durdurma skorlanan fold'da (validation_0-auc), fold skorları bizim fold'larla uyuşmuyor (fold4 0.9515 vs bizde ~0.945) → farklı bölme, kullanılamaz. Yeni banka yok.
- tarama 18 Kasım 20:35: yeni yok.
- 19 Kasım sabah taraması: yeni banka yok. Yeni: DavutKursun 'One Model, No Public Inputs' (XGB-from-GLM bag, CV 0.95069, kendi encoder'ları; oof_xgb_glm_bag.csv + oof_single.csv + test'ler) ve goodpjw step C dosyası (indirilmemiş). v34a = v33a + time_of_day λ0.05 (Masaüstü).
- v34a v33a ile Spearman 0.9999997 → anlamsız, Masaüstünden silindi. Önerilen 3 fikir: (1) DavutKursun XGB-GLM bag stack üyesi, (2) aynı dosyalar karışım bileşeni, (3) goodpjw step C+D+E ortalaması + yumuşatma (public). İndirme onayı bekleniyor.
- tarama 19 Kasım 01:35: yeni yok (DavutKursun/step C indirme onayı bekleniyor).
- v35a = smooth((L stepC + L stepD + L stepE)/3) hours/balance/distance (Masaüstü; public yolu, v33a 0.95494 referans).
- DAVUT (src/add_davut.py; ext/davut 76MB): fold'lar aynı, sızıntı yok; bag OOF 0.95069, glm 0.94957, xgb_glm 0.95041 (stack ile corr ≤0.995). Stack üye: temiz +0.4e-5 (4/5), tam +1.1e-5 (4/5) → gürültü; karışım bileşeni %6/%12.5: -0.8/-3.1e-5. SIFIR. v35a (stepC+D+E) public testi bekliyor.
- tarama 19 Kasım 02:35: yeni yok.
- v35a YÜKLENDİ: public 0.95488 (stepC+D+E + yumuşatma; v33a 0.95494, v31c 0.95496'dan düşük). Public yolu final: v33a (D+E dengeli) veya v31c (en yüksek public). CV yolu: v32c.
- !!! SIFIR-DOLANDIRICILIK BÖLGELERİ (19 Kasım; daoviet/goodpjw/Weni Mohamed'in public bulgusu; src/zones.py): z1 merchant_risk<13.1 (12,736 satır, 0 fraud); 8 risk bayrağı temiz (6 bool + cvv=0 + disputes=0) ve z2 vel≤4.1&risk≤20, z3 vel≤4.1&risk≤33.8, z4 vel≤6.0&risk≤25 → toplam 36,914 train satırı, 0 fraud.
  Bizim v32 karışım OOF'unda bu satırları en alta göndermek: z1 +2.33e-5, z3 +1.08, z4 +0.45, HEPSİ +3.68e-5 (5/5); z1 kenarı nested (4 fold'da bulunup 5.'de) her fold'da 13.1, tutulan bölgede 0 fraud, +1.8..+3.0e-5. GERÇEK, DÜRÜST KAZANÇ.
  v36a = v32c + bölgeler (CV yolu), v36b = v33a + bölgeler (public yolu). Masaüstü. goodpjw step I (144 üye, busya dahil, nested +16.5, public 0.95504) indirilebilir.
- v36a YÜKLENDİ: public 0.95392 (v32c 0.95389 → +0.00003, bölgeler public'te de doğrulandı). v36b: 0.95496 (v33a 0.95494 → +0.00002). FİNAL: CV yolu v36a, public yolu v36b. Sıradaki: goodpjw step I (144 üye, nested +16.5) + bölgeler.
- v37a (src/make_v37.py) = goodpjw step I (indirildi ext/gboard; public 0.95504) + yumuşatma (bölge dışı satırlarda) + bölgeler en altta. Masaüstü; public yolu adayı.
- v37a YÜKLENDİ: public 0.95508 (step I 0.95504 + yumuşatma → +0.00004). EN İYİ PUBLIC. FİNAL: CV yolu v36a (0.95392), public yolu v37a (0.95508).
- 19 Kasım: İSİMLENDİRME KURALI (kullanıcı): bundan sonra CV yolu dosyaları ...a, public yolu dosyaları ...b. Güncel: CV v36a (0.95392), public v37a→(public yolu; eski isim) 0.95508.
- v37a'nın kopyası v37b olarak kaydedildi (public yolu; aynı içerik, public 0.95508).
- WENI BPE BANKASI (indirildi ext/weni 28MB; src/add_weni.py): 7 üye OOF 0.9437–0.9509, sızıntı yok, stack ile corr 0.79–0.997. Stack'e 7'si birlikte: temiz -0.8e-5 (2/5), tam -0.7e-5 → ZARARLI/SIFIR. BPE bilgisi bizde zaten (rakam/token anahtarları). v38 yapılmadı; CV v36a, public v37b kalıyor.
- tarama 19 Kasım 16:35: goodpjw2008/s6e11-board-model-pinned-inputs (Davut + Weni kopyaları + YENİ yekenot TabM PyTabKit OOF+test ~28MB). İndirme onayı bekleniyor.
- yekenot TabM İNDİRİLDİ (ext/yk_tabm 28MB): OOF 0.94900, max corr 0.981, sızıntı yok; stack temiz +0.4e-5 (3/5), tam +0.3e-5 → SIFIR. Adaylar değişmedi: CV v36a, public v37a/v37b.
- 2s rapor 19 Kasım 17:19: yeni banka yok (goodpjw pinned-inputs işlendi; yekenot TabM sıfır). LB ilk 3 aynı (0.96032/0.95992/0.95752); 0.95508 kümesi (goodpjw 163 gönderim dahil) — biz v37a ile aynı skorda, yaklaşık 14–20. sıra. Final: CV v36a (0.95392), public v37a/v37b (0.95508).
- tarama 19 Kasım 17:35: yeni yok.
- tarama 19 Kasım 18:35: yeni yok.
- 2s rapor 19 Kasım 19:16: yeni OOF banka yok (malyshevdanil nov19-evening-public-ladder = public merdiven dosyaları). LB ilk 9 aynı; 0.95511–0.95513 küçük yeni küme (Malyshev 0.95512); biz 0.95508. Final: CV v36a, public v37a/v37b.
- KURAL FİKİRLERİ (src/rule_ideas.py, nested; taban = v36a OOF 0.95276): R1 ek sıfır-fraud kutuları (auth×channel×desil) tutulan fold'da 60,790 satırda 79 fraud → -311e-5; R2 kesin-fraud kutuları en üste (237 satır, 174 fraud) -2.5e-5; R3 yumuşak düşürme -14..-112e-5. HEPSİ ZARARLI. Sadece z1–z4 gerçek (goodpjw'nin bulgusuyla uyumlu).
- tarama 19 Kasım 19:35: yeni yok.
- tarama 19 Kasım 20:35: yeni yok (sriram00777 pinned-inputs güncellemesi = public dosya kopyaları).
- 2s rapor 19 Kasım 21:16: yeni banka yok (sriram pinned-inputs = public kopyalar). LB ilk 9 aynı; 0.95511–0.95513 kümesi büyüyor; biz 0.95508. Final: CV v36a, public v37a/v37b.
- tarama 19 Kasım 21:35: yeni yok.
- tarama 19 Kasım 22:35: yeni yok.
- 2s rapor 19 Kasım 23:16: yeni banka yok; LB ilk 9 aynı, 10.–11. 0.95514–0.95515 (küçük public adımlar); biz 0.95508. Final: CV v36a, public v37a/v37b.
- tarama 19 Kasım 23:35: yeni yok.
- tarama 20 Kasım 00:35: yeni yok.
- 2s rapor 20 Kasım 01:16: yeni banka yok (dataset listesi 19 Kasım 17:00'den beri aynı); LB ilk 13 değişmedi (1. 0.96032); biz 0.95508. Final: CV v36a, public v37a/v37b.
- tarama 20 Kasım 01:35: yeni yok.
- tarama 20 Kasım 02:35: yeni yok.
- kontrol 20 Kasım 02:41: Code: 'Fraud Signal Lab' 0.95512, 'BPE+TabM Ensemble' 0.95508, 'Gram-Schmidt Optimization' (public karışımları); Discussion: daoviet 'Overfitting to public LB', TabPFN sorusu — yeni yöntem/banka yok.
- 2s rapor 20 Kasım 03:16: yeni banka yok. LB: Dharun MK 1.'liğe çıktı (0.96035, 94 gönderim), Smart Manoj 2. (0.96032); srikalyan 0.95593; kazuhiro3381 0.95520 (10.). Biz 0.95508. Final: CV v36a, public v37a/v37b.
- tarama 20 Kasım 03:35: yeni yok.
- 20 Kasım: goodpjw Board Model v14 public 0.95531. Adımlar: K (0.95519, nested +36.3 5/5 — güçlü CV), L (0.95527, replay +10.1 5/5, nested +0.5), M (0.95531, replay −10.8 vs L = board uydurma). Çıktılarda submission_step_k.csv, step_l.csv var (~8MB her biri). Plan: K ve L + bizim yumuşatma + bölgeler → v38b/v39b. İndirme onayı bekleniyor.
- v38b = step L + yumuşatma + bölgeler; v39b = step K + yumuşatma + bölgeler (Masaüstü; public yolu).
- v38b YÜKLENDİ: 0.95533 (step L 0.95527 + yumuşatma/bölgeler → +6); v39b: 0.95523 (step K 0.95519 → +4). En yüksek public v38b. Public yolu adayı: v38b (veya CV desteği daha güçlü v39b). CV yolu: v36a.
- v40a = v32n karışımı + bölge-farkında yumuşatma (bölge satırları yumuşatmaya katılmaz) + bölgeler (CV yolu; v36a'da bölge satırları komşu ortalamalarına giriyordu). v40b = smooth(0.5 L(K) + 0.5 L(L)) + bölgeler (public yolu).
- v40a YÜKLENDİ: 0.95389 (v36a 0.95392'den -3 → bölge-farkında yumuşatma CV dosyasında işe yaramadı; v36a kalıyor). v40b: 0.95529 (v38b 0.95533'ten -4; K+L ortalaması). FİNAL: CV v36a (0.95392), public v38b (0.95533) [v40b daha dengeli yedek].
- 20 Kasım: kullanıcı isteğiyle saatlik tarama (658026b4) kaldırıldı → 10 dakikada bir tarama cron'u kuruldu (board adımları, yeni bölgeler dahil). 2 saatlik rapor devam ediyor. Bilgisayar caffeinate ile 24 saat uyanık.
- tarama 20 Kasım 15:11: YENİ mayankraaz/s6e11-fraud-lab-reproducible-predictions (bağımsız model; independent_train_predictions.csv 32.8MB + test 8.6MB + manifest; goodpjw'nin 98/2 karışımındaki model). Fold uyumu bilinmiyor; indirme onayı bekleniyor. Diğerleri (malyshev nov20, asteriospanoras) public dosyalar.
- tarama 20 Kasım 15:20: yeni yok (Mayank indirme onayı bekleniyor).
- tarama 20 Kasım 15:30: yeni yok.
- tarama 20 Kasım 15:40: yeni yok.
- tarama 20 Kasım 15:50: yeni yok ('Own Models Only' 0.95155, FinTFM 0.941 — zayıf; goodpjw yeni adım yok).
- tarama 20 Kasım 16:00: yeni yok.
- tarama 20 Kasım 16:10: yeni yok.
- tarama 20 Kasım 16:20: yeni yok.
- tarama 20 Kasım 16:30: yeni yok.
- tarama 20 Kasım 16:41: goodpjw v16 step N 0.95533 = board uydurma (nested -17.7, 0/5); goodpjw'ye göre CV'nin desteklediği dosya hâlâ step I (bizde v37a). megayak RealMLP üyesi güncellendi (önceki sürüm stack'te sıfırdı). Kayda değer yeni yok.
- tarama 20 Kasım 16:50: yeni yok.
- tarama 20 Kasım 17:00: yeni yok.
- tarama 20 Kasım 17:10: yeni yok.
- 2s rapor 20 Kasım 17:16: yeni banka yok (megayak RealMLP güncellemesi). LB: Smart Manoj 0.96052 tekrar 1., Dharun 0.96035; Lebxgue 0.95582 (6.); 0.95533 kümesi (goodpjw step N) ~12–20; biz v38b 0.95533 ile bu kümede. Final: CV v36a, public v38b.
- tarama 20 Kasım 17:20: yeni yok.
- MAYANK İNDİRİLDİ (ext/mayank, 41MB): README'ye göre 3 fold (seed 2026) %80 geliştirme alt kümesinde + %20 ayrılmış holdout; seed-42 5-fold OOF DEĞİL, yazar 'başka bankayla körü körüne stack'leme' diyor. Modeller: ham 4 yapraklı LGBM, rakam GLM, rakam LGBM (bizde zaten var). KULLANILMAZ (fold uyumsuz = sızıntı riski).
- tam tarama 20 Kasım 17:25 (iki yol): CV yolu için yeni dürüst banka yok (megayak RealMLP güncel sürüm, megayak per-value+digit TE stack 0.95241 çıktısız); public yolu için goodpjw'nin son adımı N board uydurma (nested -17.7), CV destekli yeni adım yok. Tartışmalarda yeni bilgi yok.
- DISCUSSION TAM TARAMA (20 Kasım, 25 konu): yeni okunanlar — 760288 daoviet "Overfitting to public LB" (içeriksiz şaka); 758700 Ravi "Is your CV supporting…" (kullanıcının yapıştırdığı yorum Thillaiambalam Arumugam'ın; herkes dürüst CV'de 1e-5'te tıkalı); 757897 Yash Teotia probing simülasyonu (OOF'ta 50 rastgele eğim: public +0.00027, private −0.00010; "Strike 9" dosyası public olmayan GPT-2 medium içeriyor; iki bağımsız stack ortalaması CV'de 0 ama public +); 755149 Yash skor merdiveni (GLM'den boost +0.00056, rakam anahtarları +0.00147; public tek gönderim ±0.003 sd, iki model farkı ±0.0003); 759450'ye KouXiang yorumu (aynı LM doygunluğu, nested TE fold paylaşımı yanlılığı). YENİ UYGULANABİLİR BİLGİ YOK; bulgular bizim stratejimizi (CV + public hedge) destekliyor.
- tarama 20 Kasım 17:30: yeni yok.
- tarama 20 Kasım 17:40: yeni yok.
- tarama 20 Kasım 17:47 (kullanıcı isteği): yeni yok (Zöhrab ve DavutKursun defterlerinin yeni sürümleri, skorlar 0.95285/0.95338).
- 20 Kasım: GPT-2 MEDIUM planı (Strike 9'da var; S6E10'da medium/large +0.5..1.1e-4 CV): megayak'ın compact LM kodu (ext/mlm_code) GPT2 env ile medium'a uyarlandı → kaggle_notebook/lm_medium/ (lm_member.py + s6e11_gpt2_medium_lm.ipynb, Masaüstü kopyası). EPOCHS=4, REP_EPOCHS=30 (bütçe için). Önce bench ile süre ölçülecek.
- tarama 20 Kasım 17:50: yeni yok.
- tarama 20 Kasım 18:00: yeni yok. (GPT-2 medium defteri kullanıcı hesabında Run All ile başladı.)
- tarama 20 Kasım 18:10: yeni yok. GPT-2 medium oturumu 11 dk'dır çalışıyor (çıktılar iframe içinde, okunamadı).
- tarama 20 Kasım 18:20: yeni yok.
- tarama 20 Kasım 18:28 (kullanıcı isteği): yeni dataset yok; Code listesi arka plan sekmesinde yüklenmedi.
- tarama 20 Kasım 18:30: yeni yok (goodpjw dosyaları step M'ye kadar, N = submission.csv; yeni adım yok).
- tarama 20 Kasım 18:40: yeni yok.
- tarama 20 Kasım 18:50: yeni yok (malyshevdanil nov20-late-public-residual = public dosyalar).
- tarama 20 Kasım 19:00: yeni yok.
- tarama 20 Kasım 19:10: yeni yok.
- 2s rapor 20 Kasım 19:16: yeni OOF banka yok (Malyshev nov20-late = public). LB ilk 6 aynı; kazuhiro3381 0.95549 (7.), odie7710 0.95542; biz v38b 0.95533 ~15. civarı. GPT-2 medium defteri kullanıcı hesabında çalışıyor (bench sonucu bekleniyor). Final: CV v36a, public v38b.
- tarama 20 Kasım 19:20: yeni yok.
- tarama 20 Kasım 19:30: yeni yok.
- tarama 20 Kasım 19:40: yeni yok.
- tarama 20 Kasım 19:50: yeni yok.
- tarama 20 Kasım 20:00: yeni yok.
- tarama 20 Kasım 20:10: yeni yok.
- tarama 20 Kasım 20:20: yeni yok.
- tarama 20 Kasım 20:30: yeni yok.
- tarama 20 Kasım 20:40: yeni yok.
- tarama 20 Kasım 20:50: yeni yok (sriram pinned-inputs güncellemesi = public kopyalar).
- tarama 20 Kasım 21:00: yeni yok.
- tarama 20 Kasım 21:10: yeni yok.
- 2s rapor 20 Kasım 21:16: yeni OOF banka yok (sriram pinned-inputs = public). LB: ALTUNOK 0.95608→0.95632 (40 gönderim); ilk 3 aynı; biz v38b 0.95533 ~15. Final: CV v36a, public v38b.
- tarama 20 Kasım 21:20: yeni yok.
- tarama 20 Kasım 21:30: yeni yok.
- tarama 20 Kasım 21:40: yeni yok.
- tarama 20 Kasım 21:50: yeni yok (asteriospanoras board-files güncellemesi = public dosyalar).
- tarama 20 Kasım 22:00: yeni yok.
- tarama 20 Kasım 22:10: yeni yok.
- tarama 20 Kasım 22:20: yeni yok.
- tarama 20 Kasım 22:30: yeni yok.
- tarama 20 Kasım 22:40: yeni yok.
- tarama 20 Kasım 22:50: yeni yok.
- tarama 20 Kasım 23:00: yeni yok.
- tarama 20 Kasım 23:10: yeni yok.
- 2s rapor 20 Kasım 23:16: yeni OOF banka yok (son: asteriospanoras public 18:44). LB ilk 9 aynı; Goncalo Alves 0.95542 (10.); biz v38b 0.95533 ~16. Final: CV v36a, public v38b. GPT-2 medium bench sonucu bekleniyor.
- tarama 20 Kasım 23:20: yeni yok. (LB: biz 36./2493, 0.95533)
- tarama 20 Kasım 23:30: yeni yok.
- tarama 20 Kasım 23:40: yeni yok.
- tarama 20 Kasım 23:50: yeni yok.
- tarama 21 Kasım 00:00: yeni yok.
- tarama 21 Kasım 00:10: yeni yok.
- tarama 21 Kasım 00:20: yeni yok.
- tarama 21 Kasım 00:30: yeni yok.
- tarama 21 Kasım 00:40: yeni yok.
- tarama 21 Kasım 00:50: yeni yok.
- tarama 21 Kasım 01:00: yeni yok.
- tarama 21 Kasım 01:11: yeni yok.
- 2s rapor 21 Kasım 01:16: gece sessiz — yeni dataset/banka yok (son 20 Kasım 18:44); LB ilk 10 aynı; biz 36. (0.95533). Final: CV v36a, public v38b.
- tarama 21 Kasım 01:20: yeni yok.
- tarama 21 Kasım 01:30: yeni yok.
- tarama 21 Kasım 01:40: yeni yok.
- tarama 21 Kasım 01:50: yeni yok.
- tarama 21 Kasım 02:00: yeni yok.
- tarama 21 Kasım 02:10: yeni yok.
- tarama 21 Kasım 02:20: yeni yok.
- tarama 21 Kasım 02:30: yeni yok.
- tarama 21 Kasım 02:40: yeni yok.
- tarama 21 Kasım 02:50: yeni yok.
- tarama 21 Kasım 03:00: yeni yok.
- tarama 21 Kasım 03:10: yeni yok.
- 2s rapor 21 Kasım 03:16: yeni dataset yok (son 20 Kasım 18:44). LB: Dharun MK 0.96153 ile 1. (104 gönderim), Smart Manoj 0.96063; srikalyan 0.95617; biz 41. (0.95533). Final: CV v36a, public v38b.
- tarama 21 Kasım 03:20: yeni yok.
- tarama 21 Kasım 03:30: yeni yok (goodpjw pinned-inputs güncellemesi: tek yeni dosya malyshev step_l_moved public CSV; diğerleri bizde).
- tarama 21 Kasım 03:40: yeni yok.
- tarama 21 Kasım 03:50: yeni yok.
- tarama 21 Kasım 04:00: yeni yok.
- tarama 21 Kasım 04:10: yeni yok.
- tarama 21 Kasım 04:20: yeni yok.
- tarama 21 Kasım 04:30: yeni yok.
- tarama 21 Kasım 04:40: yeni yok.
- tarama 21 Kasım 04:50: yeni yok.
- tarama 21 Kasım 05:00: yeni yok.
- tarama 21 Kasım 05:10: yeni yok.
- 2s rapor 21 Kasım 05:16: yeni dataset yok (goodpjw pinned-inputs 00:20 = bilinen dosyalar). LB: Dharun 0.96153, Smart Manoj 0.96070 (200 gönderim), srikalyan 0.95627; biz 49. (0.95533) — 0.95533 üstü küme büyüyor. Final: CV v36a, public v38b.
- tarama 21 Kasım 05:20: yeni yok.
- tarama 21 Kasım 05:31: yeni yok (Code listesi arka plan sekmesinde yüklenmedi).
- tarama 21 Kasım 05:40: yeni yok.
- tarama 21 Kasım 05:50: yeni yok.
- tarama 21 Kasım 06:00: yeni yok.
- tarama 21 Kasım 06:10: yeni yok.
- tarama 21 Kasım 06:20: yeni yok.
- tarama 21 Kasım 17:46 (kullanıcı isteği): goodpjw v24 public 0.95546 (step R; PM8r8b public dosyası, OOF yok = CV okuması yok). Step Q 0.95540 nested +0.7 (4/5) — CV destekli yeni adım (submission_step_q.csv). Step P replay -14.6 (board). Yeni public dosyalar: areebbb/dennis6886 'Which Signals Rank Fraud' 0.95547, malyshev nov21 paketleri (public). Öneri: v41b = step Q + yumuşatma + bölgeler. İndirme onayı bekleniyor (~8MB).
- tarama 21 Kasım 17:50: yeni yok (step Q indirme onayı bekleniyor).
- tarama 21 Kasım 18:01: yeni yok.
- 21 Kasım: v41b = step Q + yumuşatma + bölgeler (src/make_v41.py).
- tarama 21 Kasım 18:11: yeni yok (asteriospanoras 'Will the Top Survive Private?' public 0.95542 — public blend, CV desteği yok; dataset'ler aynı).
- tarama 21 Kasım 18:20: yeni yok.
- tarama 21 Kasım 18:30: yeni yok (dataset'ler ve discussion aynı).
- 21 Kasım: v41b public 0.95544 (v38b 0.95533'ü geçti; step Q yalın 0.95540). Public yolu adayı artık v41b.
- tarama 21 Kasım 18:40: yeni yok (goodpjw adımları Q'da, dataset'ler aynı).
- tarama 21 Kasım 18:50: yeni yok.
- tarama 21 Kasım 19:00: yeni yok.
- tarama 21 Kasım 19:10: yeni yok.
- 2s rapor 21 Kasım 19:19: yeni OOF banka/board adımı yok (goodpjw son adım Q; dataset'ler 13:25'ten beri aynı). Leaderboard'a bakılmadı (sekme kullanıcıda). Final: CV v36a (0.95392), public v41b (0.95544). Sürüyor: nested bölge keşfi testi (src/zone_nested.py).
- tarama 21 Kasım 19:20: yeni yok.
- YENİ BÖLGE ARAMASI (21 Kasım, src/zone_search.py, zone_check.py, zone_nested.py): 3 taban × 90 özellik çifti × yön × eşik ile 0-fraud kutuları arandı; 4.5–10k yeni satırlık adaylar çıktı (ör. saat≤7 & yaş<20; hız≤18.6 & risk<17). Platt ile 'beklenen 50–115 fraud' görünse de stack'in alt %10'unda gerçek fraud oranı 0 → kutulu kalibrasyonla beklenen yalnızca 1.8–5 fraud (P(0)=0.007–0.16; ~2000 arama sonrası şans). Tam nested arama (beklenen≥15) hiç aday bulmadı. SONUÇ: yeni bölge YOK; z1–z4 dışında gerçek kural yok.
- tarama 21 Kasım 19:30: yeni yok.
- tarama 21 Kasım 19:40: yeni yok.
- tarama 21 Kasım 19:50: yeni yok.
- tarama 21 Kasım 20:00: yeni yok (goodpjw pinned-inputs 16:58 güncellendi: public skorlu test dosyaları + davut OOF (bizde var); malyshev nov21-step-r-public-frontier = public sıralamalar, OOF yok; goodpjw defteri yeniden çalışıyor, çıktı boş — yeni adım gelebilir).
- tarama 21 Kasım 20:11: goodpjw v26 public 0.95548 (step S = submission.csv: 0.95547 public dosyasından 'fusion residual', 152 üye; R ile korelasyon 0.99994). R ve S için nested/replay CV satırı YOK → board uydurma, CV desteği yok. step_r.csv çıktıda.
- tarama 21 Kasım 20:21: yeni yok.
- tarama 21 Kasım 20:30: yeni yok.
- tarama 21 Kasım 20:40: yeni yok.
- tarama 21 Kasım 20:50: yeni yok.
- tarama 21 Kasım 21:00: yeni yok.
- tarama 21 Kasım 21:10: yeni yok.
- 2s rapor 21 Kasım 21:16: yeni OOF banka yok. goodpjw v26 step S 0.95548 (CV desteği yok). LB: ilk 2 aynı (Dharun 0.96153, Smart Manoj 0.96070); 강북구집돌이 0.95754 3., ALTUNOK 0.95632 4.; 0.95551 kümesi 13–21. Biz v41b 0.95544 ile 50. Final: CV v36a (0.95392), public v41b (0.95544). Discussion'da yeni konu yok.
- tarama 21 Kasım 21:20: yeni yok (sriram00777 s6e11-pinned-inputs-095422 = public test CSV'leri, OOF yok).
- tarama 21 Kasım 21:30: yeni yok.
- tarama 21 Kasım 21:40: yeni yok.
- tarama 21 Kasım 21:51: yeni yok.
- tarama 21 Kasım 22:01: yeni yok.
- tarama 21 Kasım 22:10: yeni yok.
- tarama 21 Kasım 22:20: yeni yok.
- tarama 21 Kasım 22:30: yeni yok.
- tarama 21 Kasım 22:40: yeni yok.
- tarama 21 Kasım 22:50: yeni yok.
- tarama 21 Kasım 23:00: yeni yok.
- tarama 21 Kasım 23:10: yeni yok.
- 2s rapor 21 Kasım 23:16: yeni OOF banka yok (son: sriram public CSV'leri 18:13). goodpjw son adım S (CV yok). LB: ilk 3 aynı; Nibedita Biswal 0.95664 yeni 4.; BLACK EAGLE 0.95562 13.; biz v41b 0.95544 ile 54. Final: CV v36a (0.95392), public v41b (0.95544).
- tarama 21 Kasım 23:20: yeni yok.
- tarama 21 Kasım 23:30: yeni yok.
- tarama 21 Kasım 23:40: yeni yok.
- tarama 21 Kasım 23:50: yeni yok.
- tarama 22 Kasım 00:00: yeni yok.
- tarama 22 Kasım 00:10: yeni yok.
- tarama 22 Kasım 00:20: yeni yok.
- tarama 22 Kasım 00:30: yeni yok.
- tarama 22 Kasım 00:40: yeni yok.
- tarama 22 Kasım 00:50: yeni yok.
- tarama 22 Kasım 01:00: yeni yok.
- tarama 22 Kasım 01:10: yeni yok.
- 2s rapor 22 Kasım 01:16: yeni OOF banka yok (dataset'ler 21 Kasım 18:13'ten beri aynı; goodpjw son adım S). LB: ilk 3 aynı; Nibedita 0.95680 (4.); biz v41b 0.95544 ile 61. Final: CV v36a (0.95392), public v41b (0.95544).
- tarama 22 Kasım 01:20: yeni yok.
- tarama 22 Kasım 01:30: yeni yok.
- tarama 22 Kasım 01:41: yeni yok.
- tarama 22 Kasım 01:50: yeni yok.
- tarama 22 Kasım 02:00: yeni yok.
- tarama 22 Kasım 02:10: yeni yok.
- tarama 22 Kasım 02:20: yeni yok.
- tarama 22 Kasım 02:30: yeni yok.
- tarama 22 Kasım 02:40: yeni yok.
- tarama 22 Kasım 02:50: yeni yok.
- tarama 22 Kasım 03:00: yeni yok.
- tarama 22 Kasım 03:10: yeni yok (goodpjw pinned-inputs 00:01 = public skorlu test dosyaları, ör. malyshev round4 0.95541; OOF yok).
- 2s rapor 22 Kasım 03:16: yeni OOF banka yok (goodpjw pinned-inputs 00:01 = public dosyalar). LB: Dharun 0.96242 (114 gönderim), Smart Manoj 0.96140 (210) — probing artıyor; 3-10 aynı. Biz v41b 0.95544 ile 66. Final: CV v36a (0.95392), public v41b (0.95544).
- tarama 22 Kasım 03:20: yeni yok (goodpjw defteri yeniden çalışıyor, çıktı boş — yeni adım gelebilir).
- tarama 22 Kasım 03:30: goodpjw yeni sürüm 'LB 0.95553' (slug s6e11-board-model-realmlp-lb-0-95553) çalışıyor, çıktı henüz yok; sonraki taramada CV satırlarına bakılacak.
- tarama 22 Kasım 03:40: goodpjw v27 'LB 0.95553' = step T (step S'nin 0.95551 public dosyasına doğru hareketi; CV satırı YOK → board uydurma). step_s.csv artık ayrı çıktı. Kayda değer değil.
- tarama 22 Kasım 03:50: yeni yok.
- tarama 22 Kasım 04:00: yeni yok.
- 22 Kasım: kullanıcı onayıyla gereksiz ext klasörleri çöp kutusuna taşındı (~/.Trash/s6e11_ext_20261122_0404): alexc wg sov davut mayank tp msv10 weni yk_tabm yk_torch kirderf gx naumov dk nb3_mos alex_new2 megayak_mlp.
- tarama 22 Kasım 04:10: yeni yok.
- tarama 22 Kasım 04:20: yeni yok.
- tarama 22 Kasım 04:30: yeni yok.
- 22 Kasım: KULLANICI YANLIŞLIKLA cache/ ve .venv/ SİLDİ (çöpte yok). .venv Python 3.12 ile yeniden kuruldu (numpy 2.5, pandas 3.1, sklearn 1.9, lightgbm, xgboost, catboost, pyarrow). cache/stack_O/T yeniden kuruldu: stack_wide.py C=0.03 --plus --v3 --mlm --qmap --q17 --gp --gp2 --qc --nb --g26 --yk --save → 176 üye 0.95254 (aynı). make_v32 yeniden: stack_v32 OOF/test ve v32n/v32a eski dosyalarla FARK 0.0. yk_torch çöpten geri alındı (--yk için gerekli). leaky_members.csv ve busya_Z_oof.npy yeniden üretiliyor. te2/te3/keys3/aux_feats (eski deney önbellekleri) gerekirse src/te2.py, te3.py, aux_feats.py ile yeniden üretilir.
- tarama 22 Kasım 18:14: goodpjw v29 'LB 0.95559' — step U/V/W, hepsi public dosyalara doğru kaydırma (0.95554/0.95557/0.95559), CV satırı YOK → board uydurma. malyshev nov22-public-frontier = public. Kayda değer değil.
- tarama 22 Kasım 18:20: yeni yok.
- 22 Kasım: önbellek kurtarma TAMAM — leaky_members.csv (9 sızıntılı, 167 temiz, temiz CV 0.95232) ve busya_Z_oof.npy (+busya 0.95238, +6.0e-5 5/5) eski sonuçlarla aynı.
- tarama 22 Kasım 18:30: yeni yok.
- tarama 22 Kasım 18:40: yeni yok.
- tarama 22 Kasım 18:50: yeni yok (goodpjw defteri yeniden çalışıyor, çıktı boş).
- tarama 22 Kasım 19:00: yeni yok (goodpjw yeni sürüm 'LB 0.95560' çalışıyor, çıktı henüz yok).
- tarama 22 Kasım 19:10: goodpjw 'LB 0.95560' = step X (W ile korelasyon 0.999995; CV satırı yok → board). Kayda değer değil.
- 2s rapor 22 Kasım 19:16: yeni OOF banka yok. goodpjw step U–X (0.95553–0.95560, CV yok). LB: Weni Mohamed 0.95827 (3.), ALTUNOK 0.95740, srikalyan 0.95703, Lebxgue 0.95685; biz v41b 0.95544 ile 121. (public dosya kopyaları yayıldı). Final: CV v36a (0.95392), public v41b (0.95544). Önbellek/venv kurtarıldı.
- tarama 22 Kasım 19:20: yeni yok.
- tarama 22 Kasım 19:30: yeni yok.
- tarama 22 Kasım 19:40: yeni yok.
- tarama 22 Kasım 19:50: yeni yok.
- tarama 22 Kasım 20:00: yeni yok.
- 23 Kasım: v42b = step X (0.95560, CV yok) + yumuşatma + bölgeler (src/make_v42.py). Yedek public dosyası.
- 23 Kasım: v42b public 0.95566 (step X 0.95560 + yumuşatma/bölgeler +6). En yüksek public. CV desteği yok (board). Adaylar: CV v36a (0.95392), public v41b (0.95544, Q nested destekli) / v42b (0.95566, board).
- 23 Kasım: v42b ile LB 17. sıra (121'den).
- 23 Kasım: GPT-2 medium defteri (kullanıcı hesabı notebook198ba87cc2) hiç çalışmamış: girdi olarak yarışma + orijinal dataset eklenmemiş (IndexError). Kodda 2 hata düzeltildi: ctypes.windll (Linux'ta çöker) korumaya alındı; eğitim bf16 → T4'te (cc<8) fp16 + GradScaler. Kurulum hücresi eksik girdide Türkçe uyarı veriyor. Yeni defter Masaüstü s6e11_gpt2_medium_lm.ipynb.
- tarama 23 Kasım 01:10: yeni yok.
- 23 Kasım: GPT-2 medium BENCH (T4, fp16): check OK (fp16 vs fp32 LLR fark ort. 0.027); train b32 85, b64 101 rows/s (8.4 GB); score b256 176 rows/s. Oturum durduruldu.
- tarama 23 Kasım 01:27: yeni yok.
- 23 Kasım: GPT-2 medium fold 0 kısa koşu BAŞLADI (kullanıcı hesabı notebook198ba87cc2, Version 1 'gpt2-medium fold0 kisa', Save&Run All, GPU T4x2; EPOCHS=3 K_OOF=4 K_TEST=2 REP_EPOCHS=30). Tahmini ~9 saat (replica ~2.4s + eğitim 4.6s + OOF 0.9s + test 1s). Bitince çıktı: /kaggle/working/lm/out/med (oof/test fold 0). Karar: fold0 AUC + stack fold0 kazancı → kalan 4 fold.
- tarama 23 Kasım 01:31: yeni yok. GPT-2 medium fold0 koşusu başladı (log: kurulum ok, yamalar ok).
- tarama 23 Kasım 01:40: yeni yok. GPT-2 medium: ön eğitim (replica) epoch başına 4.2 dk → 30 epoch ~2.1 saat; sorunsuz.
- tarama 23 Kasım 01:50: yeni yok.
- tarama 23 Kasım 02:00: yeni yok.
- tarama 23 Kasım 02:10: yeni yok. GPT-2 medium replica 9/30 (38 dk).
- tarama 23 Kasım 02:20: yeni yok.
- tarama 23 Kasım 02:30: yeni yok.
- tarama 23 Kasım 02:40: yeni yok. GPT-2 medium replica 16/30 (68 dk).
- tarama 23 Kasım 02:50: yeni yok.
- tarama 23 Kasım 03:00: yeni yok.
- tarama 23 Kasım 03:10: yeni yok.
- tarama 23 Kasım 03:20: yeni yok. GPT-2 medium replica 25/30 (107 dk).
- tarama 23 Kasım 03:30: yeni yok.
- tarama 23 Kasım 03:40: yeni yok. GPT-2 medium replica bitti (128 dk); fold 0 eğitimi başladı.
- tarama 23 Kasım 03:50: yeni yok. GPT-2 medium fold0 eğitiminde (log 2000 adımda bir).
- tarama 23 Kasım 04:00: yeni yok. GPT-2 medium fold0 ep1 step 2000/17499, loss 1.070, 95 rows/s → epoch ~1.6 s, toplam ~9 s (12 s sınırı içinde).
- tarama 23 Kasım 04:10: yeni yok.
- tarama 23 Kasım 04:20: yeni yok.
- tarama 23 Kasım 04:30: yeni yok. GPT-2 medium fold0 ep1 8000/17499, loss 1.0552 (düşüyor).
- tarama 23 Kasım 04:40: yeni yok.
- tarama 23 Kasım 04:50: yeni yok.
- tarama 23 Kasım 05:00: yeni yok.
- tarama 23 Kasım 05:10: yeni yok.
- tarama 23 Kasım 05:20: yeni yok.
- 23 Kasım: GPT-2 medium fold0 kısa koşu BİTTİ (8.7 s): fold 0 AUC 0.945993 (tek sıra 0.945721). Karşılaştırma fold0: mlm (small, 8 epoch) 0.948506, gpt2 0.948882, g26 0.949191 → medium-3epoch tek başına ZAYIF. Çıktı oof_0.npy 4.5MB + test_0.npy 4.8MB; stack fold0 katkısı için indirme onayı bekleniyor.
- 23 Kasım: GPT-2 medium fold0 STACK TESTİ (src/med_fold0.py, fold0 satırlarında iç 5-fold × 3): medium AUC 0.945993, small LM'lerle corr 0.975–0.978. Ekleyince: 176 üye -2.7e-5, v32+3 small LM -1.0e-5, v32 tek -65e-5 → KATKI YOK/ZARARLI. Kalan 4 fold ÇALIŞTIRILMAYACAK. CV yolu v36a kalıyor.
- tarama 23 Kasım 13:40: yeni yok. malyshev 'cv-only-generalization-reserve' (148 public üye ridge meta-crossfit; sadece TEST sıralamaları, OOF yok → stack'e eklenemez; bizim stack'e benzer). goodpjw v31 'LB 0.95562' step Y/Z (CV yok, board).
- tarama 23 Kasım 13:50: yeni yok.
- tarama 23 Kasım 14:00: yeni yok.
- 23 Kasım FİKİRLER + TARAMA: LB biz 45. (v42b 0.95566); 0.95567 kümesi (areebbb 'Which Signals Rank Fraud' dosyası) 25–30. sıralar; ilk 3: Dharun 0.96345, Smart Manoj 0.96157. Discussion: Davut thread (derin ağaç tartışması, yeni bilgi yok), Takehiro Yasuda 'No public inputs 0.95137' → dataset next2060/s6e11-next2060-oof (3 üye glmboost/glmboost_pair/realmlp, aynı fold, ~65MB). CV fikri 'karışım uzayı' (rank/probit/geometrik vs logit-rank) denendi: ±0.05e-5 → SIFIR (src/mix_space.py). Öneriler: CV — next2060 bankası testi; Public — v43b (step Z + son işlem), v44b (areebbb 0.95567 + son işlem), v45b (Z+areebbb sıra ortalaması + son işlem).
- 23 Kasım: İNDİRİLDİ (onaylı): ext/next2060 (oof.csv/test.csv, 3 üye), ext/gboard/submission_step_z.csv (goodpjw v31 0.95562), ext/areeb/submission_95567.csv (areebbb 'Which Signals Rank Fraud' 0.95567).
- 23 Kasım: next2060 stack testi (src/add_next2060.py): fold eşleşmesi tam, sızıntı yok; full -0.1e-5, clean +0.7e-5 (4/5), clean+busya 0.0e-5 → SIFIR. Public: v43b (Z), v44b (areeb 0.95567), v45b (Z+areeb ort.) + yumuşatma/bölgeler (src/make_v43.py), Masaüstü.
- tarama 23 Kasım 14:12: yeni yok.
- 23 Kasım: YÜKLENDİ v43b 0.95567, v44b 0.95572 (EN İYİ public; Areeb 0.95567 + yumuşatma/bölgeler +5), v45b 0.95570. Public adayı v44b (board, CV yok). CV adayı v36a.
- 23 Kasım: v44b ile LB 21. sıra (45'ten).
- 23 Kasım REPLAY TESTİ (src/replay.py, replay2.py): public dosyaları bizim 233 üyenin TEST tahminlerine ridge ile yansıtıp (etiket yok) aynı ağırlıkları OOF'a uyguladık. Kontrol: kendi stack testimizin replay'i +42e-5 (tam-veri ağırlık sızıntısı → yöntem bizim yönümüze yanlı). Bölge-dışı uyum, stack+bölge 0.952644'e göre: v36a +20, cv_led -31, step K -77, Q -106, areeb -134, Z -146 (0/5). SONUÇ: board adımları ilerledikçe (K→Q→areeb→Z) OOF'ta tutarlı düşüş → public kazançlarının bir kısmı tahtaya uyum; private riski v44b > v41b > v36a. CV iyileştirmesi çıkmadı.
- tarama 23 Kasım 14:21: yeni yok.
- 23 Kasım: src/two_new.py — üye anlaşmazlığı özellikleri -0.66e-5 (2/5), iç içe anahtar-TE (hours/bakiye/mesafe/tutar) -1.82e-5, ikisi -2.45e-5 → SIFIR.
- 23 Kasım UYARI: karışımın 0.5 ağırlıklı parçası gcv bir REPLAY OOF'u (src/gcv_replay.py, R² 0.988); replay2 kontrolü tam-veri ağırlıklı replay'in ~+40e-5 şişebildiğini gösterdi → mix CV 0.95276 iyimser olabilir. Ama public kanıt gcv'yi destekliyor (v17a gcv'siz 0.95313 → v18a gcv .5 0.95369, +56e-5). Sonuç: v36a CV yolu adayı olarak kalır; OOF artık ~1e-5 düzeyinde ayrım için güvenilir hakem değil.
- tarama 23 Kasım 14:30: yeni yok.
- 23 Kasım: bilgisayar 30 Kasım'a kadar uyanık (caffeinate -t 640800 + uygulama keep-awake), Remote Control açık. Cron'lar yenilendi: tarama e08fd2ed (10 dk), 2s rapor 5fb29333; final adayları metni güncellendi (v36a / v44b-v41b).
- tarama 23 Kasım 14:47: yeni yok.
- tarama 23 Kasım 14:57: yeni yok.
- tarama 23 Kasım 15:07: yeni yok.
- tarama 23 Kasım 15:17: yeni yok.
- tarama 23 Kasım 15:27: yeni yok.
- tarama 23 Kasım 15:37: yeni yok.
- tarama 23 Kasım 15:47: yeni yok.
- tarama 23 Kasım 15:57: yeni yok.
- tarama 23 Kasım 16:07: yeni yok.
- tarama 23 Kasım 16:17: yeni yok.
- tarama 23 Kasım 16:27: yeni yok.
- tarama 23 Kasım 16:37: yeni yok.
- 2s rapor 23 Kasım 16:39: yeni banka/adım yok (dataset'ler 09:19'dan beri aynı; goodpjw son Z). LB ilk 12 değişmedi; biz v44b 0.95572 ile 22. Final: CV v36a, public v44b/v41b. 7 gün kaldı.
- tarama 23 Kasım 16:47: yeni yok.
- tarama 23 Kasım 16:57: yeni yok.
- tarama 23 Kasım 17:07: yeni yok.
- tarama 23 Kasım 17:17: yeni yok.
- tarama 23 Kasım 17:27: yeni yok.
- tarama 23 Kasım 17:37: yeni yok.
- tarama 23 Kasım 17:47: yeni yok.
- tarama 23 Kasım 17:57: yeni yok.
- tarama 23 Kasım 18:07: yeni yok.
- tarama 23 Kasım 18:17: yeni yok.
- tarama 23 Kasım 18:27: yeni yok (goodpjw pinned-inputs 15:18 güncellendi, defter yeniden çalışıyor).
- tarama 23 Kasım 18:37: goodpjw yeni sürüm 'LB 0.95567' çalışıyor (çıktı yok); v44b 0.95572'yi geçmiyor.
- 2s rapor 23 Kasım 18:39: yeni OOF banka yok; goodpjw yeni sürüm (0.95567) hâlâ çalışıyor. LB ilk 10 aynı; biz 22. (v44b 0.95572). 7 gün kaldı.
- tarama 23 Kasım 18:47: goodpjw step AA (0.95567 dosyasına yakın, korelasyon 0.99997; CV yok) — v44b'yi geçmiyor, kayda değer değil.
- tarama 23 Kasım 18:57: yeni yok.
- tarama 23 Kasım 19:07: yeni yok.
- tarama 23 Kasım 19:17: yeni yok.
- tarama 23 Kasım 19:27: yeni yok.
- tarama 23 Kasım 19:37: yeni yok.
- tarama 23 Kasım 19:47: yeni yok.
- tarama 23 Kasım 19:57: yeni yok.
- tarama 23 Kasım 20:07: yeni yok.
- tarama 23 Kasım 20:17: yeni yok.
- tarama 23 Kasım 20:27: yeni yok.
- tarama 23 Kasım 20:37: yeni yok (sriram pinned-inputs güncellemesi = public dosyalar).
- 2s rapor 23 Kasım 20:39: yeni OOF banka yok (sriram pinned-inputs = public dosyalar; goodpjw son adım AA, CV yok). LB ilk 10 aynı; biz 22. (v44b 0.95572). 7 gün kaldı.
- tarama 23 Kasım 20:47: yeni yok.
- tarama 23 Kasım 20:57: yeni yok.
- tarama 23 Kasım 21:07: yeni yok.
- tarama 23 Kasım 21:17: yeni yok.
- tarama 23 Kasım 21:27: yeni yok.
- tarama 23 Kasım 21:37: yeni yok.
- tarama 23 Kasım 21:47: yeni yok.
- tarama 23 Kasım 21:57: yeni yok.
- tarama 23 Kasım 22:07: yeni yok.
- tarama 23 Kasım 22:17: yeni yok.
- tarama 23 Kasım 22:27: yeni yok.
- tarama 23 Kasım 22:37: yeni yok.
- 2s rapor 23 Kasım 22:39: yeni banka/adım yok. LB ilk 10 aynı; biz 22. (v44b 0.95572). 7 gün kaldı.
- tarama 23 Kasım 22:47: yeni yok.
- tarama 23 Kasım 22:57: yeni yok.
- tarama 23 Kasım 23:07: yeni yok.
- tarama 23 Kasım 23:17: yeni yok.
- tarama 23 Kasım 23:27: yeni yok.
- tarama 23 Kasım 23:37: yeni yok.
- tarama 23 Kasım 23:47: yeni yok.
- tarama 23 Kasım 23:57: yeni yok.
- 23 Kasım DIŞ VERİ ARAMASI: Kaggle'da 'credit card fraud 2026' vb. aramalar. Aynı şemaya sahip tek veri orijinal uditjain13 (20k, zaten kullanıldı: parmak izi/ekleme işe yaramadı). Diğerleri farklı üreticiler/şemalar: mohankrishnathalla 2026 (100k, 43 özellik), drift 2026 (120k, 73 özellik), generaterealdata (çok tablolu), ULB 2013 (PCA V1–V28), IEEE-CIS, PaySim → sütunlar eşleşmiyor, eklenemez.
- 24 Kasım DISCUSSION TARAMASI: yeni konu yok (son: Takehiro 0.95137 — zaten test edildi, katkı 0; 'r kernels', 'First Competition' içeriksiz). Malyshev nov23-round2: public v42 0.95565, yeni dosya v44b'yi geçmiyor.
- tarama 24 Kasım 00:07: yeni yok.
- tarama 24 Kasım 00:17: yeni yok.
- tarama 24 Kasım 00:27: yeni yok.
- tarama 24 Kasım 00:37: yeni yok.
- 2s rapor 24 Kasım 00:39: yeni banka yok. LB: 'Jax F bc' 0.96170 ile 2. (yeni), ALTUNOK 0.95782 (8.); biz 24. (v44b 0.95572). 6 gün kaldı.
- tarama 24 Kasım 00:47: yeni yok.
- tarama 24 Kasım 00:57: YENİ BANKA bizziberri/s6e11-digit-te-shallow-trees-oof (~62MB: oof 44MB + test 18MB; aynı fold, 4 üye glm 0.94928, lgb3 0.95040, lgb4 0.95039 [fold'da early stopping → sızıntılı], xgb2 0.95028; tarif goodpjw bankasıyla aynı). İndirme onayı soruldu; beklenti ~0.
- tarama 24 Kasım 01:07: yeni yok (bizziberri onayı bekleniyor).
- tarama 24 Kasım 01:17: yeni yok (bizziberri onayı bekleniyor).
- 24 Kasım: bizziberri bankası İNDİRİLDİ (ext/bizzi, onaylı) ve test edildi (src/add_bizzi.py): fold eşleşmesi tam; lgb4 mevcut bir üyeyle corr 1.0000 (kopya); stack: full +0.2e-5, clean +0.1e-5, clean+busya +0.3e-5 (4/5) → SIFIR, eklenmedi.
- tarama 24 Kasım 01:27: yeni yok.
- tarama 24 Kasım 01:37: yeni yok.
- tarama 24 Kasım 01:47: yeni yok.
- tarama 24 Kasım 01:57: yeni yok.
- tarama 24 Kasım 02:07: yeni yok.
- tarama 24 Kasım 02:17: yeni yok.
- tarama 24 Kasım 02:27: yeni yok.
- tarama 24 Kasım 02:37: yeni yok.
- 2s rapor 24 Kasım 02:39: yeni banka yok (bizziberri test edildi, 0). LB ilk 10 aynı; biz 24. (v44b 0.95572). 6 gün kaldı.
- tarama 24 Kasım 02:47: yeni yok.
- tarama 24 Kasım 02:57: yeni yok.
- tarama 24 Kasım 03:07: yeni yok.
- tarama 24 Kasım 03:17: yeni yok.
- tarama 24 Kasım 03:27: yeni yok.
- tarama 24 Kasım 03:37: yeni yok.
- tarama 24 Kasım 03:47: yeni yok.
- tarama 24 Kasım 03:57: yeni yok.
- tarama 24 Kasım 04:07: yeni yok.
- tarama 24 Kasım 04:17: yeni yok.
- tarama 24 Kasım 04:27: yeni yok.
- tarama 24 Kasım 04:37: yeni yok.
- 2s rapor 24 Kasım 04:39: yeni banka yok. LB: Jason Seol 0.96474 (1., yeni sıçrama), Dharun 0.96423, Smart Manoj 0.96303, Weni 0.96131 — ilk sıralar probing ile hızla yükseliyor. Biz 24. (v44b 0.95572). 6 gün kaldı.
- tarama 24 Kasım 04:47: yeni yok.
- tarama 24 Kasım 04:57: yeni yok.
- tarama 24 Kasım 05:07: yeni yok.
- tarama 24 Kasım 05:17: yeni yok.
- tarama 24 Kasım 05:27: yeni yok.
- tarama 24 Kasım 05:37: yeni yok.
- tarama 24 Kasım 05:47: yeni yok.
- tarama 24 Kasım 05:57: goodpjw yeni sürüm 'LB 0.95569' (v44b 0.95572'yi geçmiyor); kayda değer değil.
- 24 Kasım TAM TARAMA: LB biz 30. (v44b 0.95572; 0.95570–0.95572 kümesi 27–39); Jason Seol 0.97051 (probing). goodpjw v35 'LB 0.95569' step AB/AC (Sriram'ın ortogonal devamına yakın, CV yok). bizziberri (Anelie) bankası güncellendi: +glmboost 0.95075, +glmboost_s1 0.95064 (zip ~33MB). Discussion: yeni teknik konu yok.
- 24 Kasım: caffeinate durmuştu → yeniden başlatıldı (-t 560000, ~1 Aralık 01:00'a kadar) + uygulama keep-awake.
- 24 Kasım: bizziberri v2 (glmboost 0.95075, glmboost_s1 0.95064) stack testi (src/add_bizzi2.py): full -0.1e-5, clean -0.1e-5, clean+busya -0.2e-5 → SIFIR. v46b = step AC (0.95569) + yumuşatma/bölgeler (src/make_v46.py), Masaüstü.
- 24 Kasım: v46b YÜKLENDİ public 0.95575 (step AC 0.95569 + yumuşatma/bölgeler +6). EN İYİ public. Public adayı v46b (CV yok).
- 24 Kasım: v46b ile LB 26. sıra (30'dan).
- 24 Kasım: tarama cron'ları güncellendi (fa399717 10 dk, d8069cbb 2 saat): public eşiği v46b 0.95575, iki yol birlikte izleniyor.
- tarama 24 Kasım 22:08: yeni yok (goodpjw 'LB 0.95570' < v46b).
- tarama 24 Kasım 22:18: YENİ BANKA xiffly/s6e11-eleven-models-oof-0-951227 (~54MB, 11 model: çoğu 'xgb_token_plan' XGBoost, başlıkta OOF 0.951227; açıklama yok, fold'lar doğrulanmalı). İndirme onayı soruldu.
- 24 Kasım: xiffly bankası İNDİRİLDİ (ext/xiffly, onaylı) ve test edildi (src/add_xiffly.py). Fold'lar FARKLI (XGB 20-fold farklı seed'ler; CatBoost/BPE 5-fold seed 20261126 vb.). Her üyede sızıntı testi +5.7..+10.5e-5 (eşik ~1e-4; 9 sızıntılı üyemiz gibi davranıyor). Temiz stack +9.0e-5 / temiz+busya +9.6e-5 görünüyor AMA tam stack (sızıntılı üyeleri zaten içeren) yalnız +0.9e-5 → kazanç sızıntı kaynaklı, gerçek değil. KULLANILMADI.
- tarama 24 Kasım 22:34: yeni yok.
- 2s rapor 24 Kasım 22:47: yeni banka yok (xiffly test edildi: sızıntılı, kullanılmadı); v46b'yi geçen public dosya yok. LB: Jason Seol 0.97051 1., 'Sean Lee' 0.96474 2. (probing); biz 26. (v46b 0.95575). 6 gün kaldı.
- tarama 24 Kasım 22:47: yeni yok.
- tarama 24 Kasım 22:58: yeni yok.
- tarama 24 Kasım 23:08: yeni yok.
- tarama 24 Kasım 23:18: yeni yok.
- tarama 24 Kasım 23:28: yeni yok.
- tarama 24 Kasım 23:38: yeni yok.
- 24 Kasım: v47b (%10 xiffly) ve v48b (%20 xiffly) = step AC + xiffly 11 üye test ortalaması + yumuşatma/bölgeler (src/make_v47.py). Public deneme.
- 24 Kasım: v47b (%10 xiffly) public 0.95570, v48b (%20 xiffly) 0.95555 — v46b 0.95575'ten düşük; xiffly public'te ZARARLI (ağırlık arttıkça düşüyor). xiffly bırakıldı. Public adayı v46b.
- 24 Kasım: kullanıcı isteğiyle otomatik taramalar DURDURULDU (fa399717 10 dk, d8069cbb 2 saat silindi).
- 25 Kasım SON CV TARAMASI: yeni dürüst banka yok (son: xiffly sızıntılı, bizziberri/next2060 sıfır). megayak target-first-lm v6 (23 Kasım): lm_oof_medium_fold0 + lm_test_medium_fold0 = GPT-2 medium SADECE fold 0 (tam OOF yok → stack'e eklenemez). Discussion: yeni teknik konu yok. Code sekmesi yüklenmedi.
- 25 Kasım TARAMA: goodpjw v? 'LB 0.95687' (+0.0011 sıçrama): step AD/AE/AG; AG, AE ile corr 0.9991 (büyük hareket); CV satırı YOK → board/probing. LB: biz 121. (v46b 0.95575); ilk 20 0.9579+ (Weni 0.96232, srikalyan 0.95902, BLACK EAGLE 0.95882, daoviet 0.95792). Discussion yeni: 'TabH2O' (Nanashi, içerik bakılmadı). Yeni OOF banka yok.
- 25 Kasım: v49b = goodpjw step AG (0.95687) + yumuşatma/bölgeler (src/make_v49.py), Masaüstü.
- 25 Kasım MODELS sekmesi tekrar: 4 model — Alex Alvord LightGBM shallow/baseline (yeni), Rajib Bahar LightGBM shallow-4/baseline-63 (eski). Hepsi ham sütun LightGBM, OOF yok → işe yaramaz.
- 25 Kasım: v49b YÜKLENDİ public 0.95691 (step AG 0.95687 + yumuşatma/bölgeler +4). EN İYİ public. Public adayı v49b (CV yok, en riskli).
- 25 Kasım: v49b ile LB 58. (121'den).
- 25 Kasım: GitHub'a yükleme yarışma sonrasına (1 Aralık+) ertelendi. Plan: src/, RESUME.md, kaggle_notebook/ + README; data/ext/oof/subs/cache/.venv hariç.
- 25 Kasım: discussion 761790 'TabH2O' (Nanashi, 2593.): H2O'nun TabPFN-benzeri temel modeli tanıtımı; skor/CV yok. Bizim TabPFN-3.5 denememiz fold0 0.9399, stack'e katkı yok → TabH2O da muhtemelen katkısız; denenmedi.
- 26 Kasım TARAMA: LB biz 96. (v49b 0.95691); ilk sıralar 0.958+ (Nibedita 0.96295, ALTUNOK 0.95986). Yeni public defterler: monya1 'Zero Fraud Zones and Rank Extrapolation' 0.95726 (3 saat önce), mzishran 'Extending Step AG' 0.95720, Areeb 'Which Signals' 0.95687, daoviet 'first top 100'. Hepsi board ekstrapolasyonu (CV yok). Yeni OOF banka yok; goodpjw yeni sürüm yok.
- 26 Kasım: v50b = monya1 (0.95726) + yumuşatma/bölgeler, v51b = mzishran (0.95720) + yumuşatma/bölgeler (src/make_v50.py), Masaüstü.
- 26 Kasım: v50b public 0.95730 (monya1 0.95726 +4), v51b 0.95724 (mzishran 0.95720 +4). EN İYİ public v50b. UYARI: Submissions sayfasında final seçimi YOK → Kaggle otomatik en iyi 2 public'i (v50b+v51b, ikisi de board) seçer; v36a için kullanıcı elle seçmeli.
- 26 Kasım: v50b ile LB 61. Yeni banka/goodpjw sürümü yok.
- 26 Kasım TARAMA: yeni public dosya v50b'yi (0.95730) geçmiyor: dennis6886 0.95726 (=monya1), hongbotrn 0.95161, ou20040313 0.95054, luthfimuthathohirin (skor yok). Yeni OOF banka yok (raj0321 436 bayt, boş). goodpjw yeni sürüm yok. Discussion yeni konu yok.
- 27 Kasım TARAMA: LB biz 113. (v50b 0.95730); ilk sıralar: Weni 0.96487, Smart Manoj 0.96427, ALTUNOK 0.96001. Yeni public: dennis6886 'rank fusion four refinements' 0.95749 (2 saat önce), liamob96 'Blend your model with public best' 0.95742. Dürüst defterler: evgendvorkin wide LM stack OOF 0.952642, tudorbeloiu 124-model stack LB 0.95305 — ikisi de bizim CV/public'in altında. Yeni OOF banka yok (sirrajnish 'anomaly features' 765KB, alakasız).
- 27 Kasım: v52b = dennis6886 (0.95749) + yumuşatma/bölgeler (src/make_v52.py), Masaüstü.
- 27 Kasım: v52b YÜKLENDİ public 0.95753 (dennis 0.95749 +4). EN İYİ public. Final önerisi: v36a + v52b.
- 27 Kasım: v52b ile LB 71. (113'ten).
- 27 Kasım TARAMA: avazaku 'Distance to Fraud Support' public 0.95754 (v52b 0.95753 ile aynı; kayda değer değil). sameershaikh27 yeni defter serisi (çıktısız/eski), debshibaditya '64 models later' (çıktısız). Discussion 762214 'Multi-Tier Risk Floors' (Call Me Cipher): 40k örneklik genel özellik seti (sirrajnish dataset'i), yarışma sütunlarıyla uyumsuz (1h/24h hız, tenure vb.) → işe yaramaz.
- 2026-11-27 tarama: mzishran 'Extending Step AG' 0.95758 ve daoviet 'first top 100' 0.95758 (her biri 7.88MB) yeni; v52b 0.95753'ün +5e-5 üstü. Discussion'da yeni bir şey yok. İndirme izni bekleniyor.
- 27 Kasım: mzishran 'Extending Step AG' ve daoviet 'first top 100' (ikisi de 0.95758) indirildi: dosyalar BİREBİR AYNI → ext/pub/mzishran_95758.csv. v53b = son işlem (src/make_v53.py), Masaüstü. Beklenti ~0.95762.
- 27 Kasım: v53b YÜKLENDİ public 0.95762 (mzishran 0.95758 +4). EN İYİ public. Final önerisi: v36a + v53b.
- 27 Kasım replay (replay2 tarifi): v36a +20.3e-5, dennis_95749 -131.8e-5 (0/5), mzishran_95758 -134.0e-5 (0/5) → yeni public dosyalar CV yoluna katkı vermez; public'teki artış board'a uyum.
- 27 Kasım CV TARAMASI: yeni OOF'lu defterler — sylvie23 V17 (GLM-offset sığ ağaç, aynı fold SKF5/42, OOF ~0.9507; V17_OOF_predictions 36.4MB + refit 8.6MB), sameershaikh27 wide pooled stack v25 (nested 0.95263, 223 üye, bizimle aynı bankalar; oof 19.6MB + sub 7.9MB), sameer seed&fold (LGBM/XGB baz, oof 202MB — zayıf, gerek yok). İndirme izni bekleniyor; beklenti düşük.
- 27 Kasım: mzishran 'Extending Step AG' defteri okundu: tarif = AG + 1.28×clip(AG−AC) (board ekstrapolasyonu; α 0/.45/.78/1.28 → .95687/.95720/.95740/.95758) + 4 bölge. YENİ: z2' = vel≤4.1 & risk≤20 (temiz bayrak şartı YOK) → train +2,235 satır 0 fraud, test +919. CV (stack v32 OOF + bölgeler): +0.74e-5 (5/5). v54a = v36a + z2' (src/make_v54.py, Masaüstü). v53b'de z2' zaten dipte (v55b = v53b, Spearman 1.0 → silindi). sylvie/sameer3 tam stack: +0.1 / −0.9e-5 → SIFIR.
- sylvie/sameer3 sonuç: full +0.1/−0.9e-5; clean +0.1/+6.0e-5; clean+busya +0.1/+4.2e-5. sameer artışı = sızıntı (leak jump +6.0e-5 ve full stack'te negatif) → KULLANILMADI. sylvie sıfır.
- 28 Kasım: v54a YÜKLENDİ public 0.95392 (= v36a 0.95392; yeni bölge public'te nötr, CV +0.74e-5). FİNAL ÖNERİSİ: v54a (CV yolu) + v53b (public 0.95762).
- 28 Kasım CODE TARAMASI (skor+tarih sırası): üstte yeni dosya yok (en yüksek 0.95758 = bizdeki mzishran; v53b 0.95762 hepsinin üstünde). rishabhbafnaiiitd 'Beginner to SOTA Guide' 0.95753 = board yürüyüşü (AG yönünde %72 capped), '+550 sıfır-fraud test satırı' = z2' benzeri, kural kodu yok. mathsonchain 0.95105, alexalvord tuning, aikoog FraudLab (çıktı yok), sameer playbook (wide stack ile aynı) → işe yarar yok. z2' KONTROL: stack'in beklediği fraud 2,235 satırda 0.68 (P(0)=0.50) → +0.74e-5 CV kazancı şans düzeyinde; v54a ≈ v36a (beklenen fark ~0).
- 28 Kasım CV ARAŞTIRMA: Datasets'te YENİ banka: dimitriostsiakoulias/s6e11-fraud-stack-oof-test-predictions (8 saat önce, 64MB, 16 üye: LGBM/XGB multi-scale TE, TabM, RealMLP, FM, GLM; aynı fold SKF5/42; tek üye CV 0.9458–0.9498, kendi stack 0.9503). Discussion'da yeni konu yok. İndirme izni bekleniyor.
- 28 Kasım: dimitrios bankası (ext/dimi, 16 üye, src/add_dimi.py): tek üye OOF 0.9458–0.9498, 14 temiz (m030/m031 sınırda +2.1). Stack: full +0.5/+0.1e-5, clean +0.3/−0.1e-5, clean+busya −0.2/−0.6e-5; hep 2–3/5 fold, fold oynaklığı ±9e-5 → SIFIR. CV yolu değişmedi (v36a).
- 28 Kasım TARAMA: YENİ public 0.95779 — dennis6886 'four refinements' (run 375264865), areebbb 'Which Signals LB 0.95779' (375205329), cartoonistbeard 'EDA XGB Blend Do not Copy' (375151627; ayrıca oof.npy 2.8MB + preds.npy 1.2MB). mzishran 'Fine-Tuning Step AG' 0.95761. Her biri 7.9MB. Discussion yeni konu yok. İndirme izni bekleniyor.
- 28 Kasım: 0.95779 dosyaları indirildi (ext/pub779): dennis/areeb/cart birbirinin aynısı (1−corr <1e-6), mzishran_95758'den 5e-5 farklı. v56b = dennis + son işlem (src/make_v56.py), Masaüstü; v53b ile Spearman 0.99995. Beklenti ~0.9578. cartoonistbeard oof.npy tek başına 0.95164 → stack testi (src/add_cart.py) çalışıyor.
- 28 Kasım: cartoonistbeard OOF (0.95164): leak jump +6.5e-5 → SIZINTILI. full +3.0e-5 (5/5) ama clean +0.4, clean+busya +0.9 → artış sızıntıdan; KULLANILMADI. CV yolu değişmedi (v36a).
- 28 Kasım: v56b YÜKLENDİ public 0.95786 (dennis 0.95779 +7). EN İYİ public. Final önerisi: v36a + v56b.
- 28 Kasım: dennis 0.95779 tarifi = areebbb V26 + %8 clip'li fark (0.95762 modele doğru). Public varyantları (src/make_v57.py, Masaüstü): v57b = dennis + yumuşatma x2 (1−ρ vs v56b 7.9e-4); v58b = dennis + %10 v36a yönü (clip 98.5%) + son işlem (1.9e-4); v59b = ikisi (1.0e-3). Yüklenecek.
- 28 Kasım: v57b 0.95768 (yumuşatma x2, −18 vs v56b), v58b 0.95776 (%10 v36a yönü, −10), v59b 0.95758 (ikisi, −28). İkisi de zararlı (etkiler toplanıyor). v56b 0.95786 en iyi kalıyor; λ x1 doğru ayar. Final: v36a + v56b.
- 28 Kasım: dennis dosyasında bölgeler tam dipte değil (zone max pct 0.0696 > 0.0527; z2' satırları 0.1195'e kadar). v60b = v56b + z2' dipte; v61b = v56b yumuşatma x0.5 (src/make_v60.py, Masaüstü).
- 28 Kasım CV: kalan fikir 'train komşularıyla test yumuşatma' kontrol edildi → 16 Kasım'da denenmiş (havuzlu sürüm CV'de sızıntılı, dürüst sürüm = mevcut tarif). Yeni dürüst CV fikri yok.
- 29 Kasım TARAMA: YENİ public areebbb 'Which Signals LB 0.95782' (run 375471211, 3 saat önce; submission.csv 7.9MB + n29_support_oof.csv 9.3MB OOF + 3 ara dosya). mzishran 'Step AG Beyond 1.60' 0.95764 (v56b'nin altında). Discussion: Samet Coşkun 'Honest stack 300+ OOF' CV 0.9527 / LB 0.9531 = bizim v36a (CV 0.95276, public 0.95392) seviyesi/altı, yeni değil. İndirme izni bekleniyor.
- 29 Kasım: areebbb 0.95782 indirildi (ext/pub782). dennis779'dan 1−ρ 6.2e-4 farklı. v62b = areeb782 + son işlem (src/make_v62.py, Masaüstü); v56b'den 1−ρ 6.1e-4. Beklenti ~0.9579. n29_support_oof (support_distance, %95 sıfır, AUC 0.477, fold aynı): leak jump −0.1 (temiz) ama stack full −0.7 / clean −0.5 / clean+busya −0.4e-5 → SIFIR/zararlı, kullanılmadı (src/add_support.py).
- 29 Kasım: v62b YÜKLENDİ public 0.95789 (areeb 0.95782 +7). EN İYİ public. Final önerisi: v36a + v62b.
- 29 Kasım: v61b/v60b (eski dennis tabanı) yerine yeni tabanda varyantlar: v63b = areeb782 + yumuşatma x0.75 (x0/x1/x2 = 0/+7/−11 ikinci derece uyumu → optimum ~x0.78); v64b = v62b + z2' dipte (src/make_v63.py, Masaüstü).
- 29 Kasım: v63b 0.95788 (x0.75, −1 vs v62b), v64b 0.95789 (z2' dipte, = v62b). Yumuşatma x1 doğru; z2' public'te nötr. Final: v36a + v62b.
- 29 Kasım TARAMA: LB biz 93. (0.95789). YENİ public: dennis6886 four refinements 0.95792 (run 375605083, sub 7.9MB), monya1 Zero Fraud Zones 0.95792 (375563836, 7.9MB), areebbb 'LB 0.95793' (375689859; sub 7.9MB + n30_oof.csv 50MB + n30 ara dosyalar). Datasets yeni: Sani Kamal 'GBDT OOF and Test' (29MB, 1 saat önce), Alen Sheriyazdanov 'Monya1 34-Model OOF Stack' (5MB), Samet Coşkun 58 OOF üye (215MB; onun stack'i CV 0.9527 = bizim seviye). Discussion yeni konu yok. İndirme izni bekleniyor.
- 29 Kasım: indirildi ext/pub792 (dennis792, monya792, areeb793 — üçü birbirinin aynısı 1−ρ ≤1.2e-6; areeb782'den 5.3e-4 farklı), areeb_n30_oof.csv (xgb/lm/calibrated), ext/sani (4 GBDT OOF 0.946–0.948), ext/monyapack (monya1 34-model LM stack npz). v65b = areeb793 + son işlem (src/make_v65.py, Masaüstü); v62b'den 1−ρ 5.3e-4. Beklenti ~0.9580. OOF testi: src/add_new29.py.
- 29 Kasım: v65b YÜKLENDİ public 0.95802 (areeb793 +9). EN İYİ public. Final önerisi: v36a + v65b.
- 29 Kasım: areebbb 0.95793 defteri incelendi. Tarif = board karışımı (%14 monya1 34-model stack) + GENİŞLETİLMİŞ BÖLGE (N30 expanded_zone): all: r<13.1 | v≤4.1&r≤21.5 | v≤5.8&r≤20.1 | v≤10&r≤13.6; clean: v≤4.1&r≤34.6 | v≤6&r≤25.3 | v≤10&r≤16.8. Train 43,086 satır 0 fraud (bizim 36,914 + 6,172 ekstra), test 18,440 (+2,629). CV (src/zone_areeb.py): ekstra satırlarda stack'in beklediği fraud 1.74 (P(0)=0.175, anlamlı değil), mix+zones OOF +2.0e-5 (5/5) ama sınırlar tüm train'de seçildi → iyimser. Kendi OOF'ları (0.95164 xgb = cartoonist sızıntılı, 0.95180 lm = monya stack) bizim stack'in altında.
- 29 Kasım: v66a = v36a + genişletilmiş bölge dipte (src/make_v66.py, Masaüstü). v36a'da ekstra satırların medyan pct 0.108, max 0.99. Public'te deneme için. (v67b = v65b + bölge: v65b'de zaten dipte, 1−ρ 2e-7 → silindi.)
- 29 Kasım: v66a YÜKLENDİ public 0.95394 (v36a 0.95392 → +2; CV +2.0e-5 ile tutarlı). Stack testi (add_new29) full: sani +0.3, monya +2.8 (4/5), areeb +5.7 (5/5, sızıntılı üye içeriyor), nonleaky +3.5 (5/5); clean sonuçları bekleniyor.
- 29 Kasım stack testi (src/add_new29.py) tamam: clean +monya +3.3 (4/5), clean+busya +4.2 (5/5); sani ~0. AMA son dosya bir KARIŞIM (stack %12.5). Karışım düzeyinde monya bileşeni (src/mix_monya.py, genişletilmiş bölgeli OOF): en iyi w=0.10 +1.28e-5 (3/5, fold oynaklığı ±5), NESTED seçim +0.14e-5 → SIFIR. Yeni CV dosyası yapılmadı. FİNAL ÖNERİSİ: v66a (CV, 0.95394) + v65b (public, 0.95802).
- 29 Kasım CODE TARAMASI (kullanıcı isteği): mathsonchain 'What Worked, What Didn't' (0.95105 tek dosya; CV ~0.9528, public 0.95387–0.95400 = bizim v66a seviyesi) çok detaylı dürüst günlük: karışımı = ortalama (goodpjw 201 stack, Yash 278 stack, DavutKursun 'The 0.9526 Wall' 92 üye nested CV 0.952611, Samet 312 stack 0.952725) + bölgeler. Davut Wall onun karışımına +6.5 (5/5), Samet +4..+7.8. BİZDE YOK: Davut Wall (davutkursun/s6e11-the-0-9526-wall-who-still-adds-signal run 372729135: oof_wall_stack.csv 33MB + test_wall_stack.csv 14MB). Samet stack'in OOF'u yayında değil; sadece 58 kendi üyesi (sametsssx/s6e11-own-oof-members 233MB; 10-fold ve pseudo-label üyeler var → sızıntı riski). Diğer: rishabh 'Digit Forensics' 4 OOF (blend 0.9467, zayıf), adilshamim8 '101' (üyeler 0.942–0.945, zayıf), kava1 lgb_v16 (tek LGB). İndirme izni bekleniyor.
- 29 Kasım: DavutKursun WALL indirildi (ext/wall). Fold aynı. stack_all (92 üye, nested) OOF 0.952611; stack_short OOF 0.952716 AMA üye sırası tüm etiketlerle seçilmiş (path_fixed) → İYİMSER, KULLANILMADI. Karışım bileşeni (src/mix_wall.py, mix+genişletilmiş bölge OOF 0.952777): stack_all w=0.30 +4.24e-5 (5/5), nested ağırlık seçimi +4.23e-5. Sızıntı testi (src/add_wall.py): stack_all jump +6.8 ama güvendiğimiz stack'ler de aynı düzeyde (own v32 +4.8, gstack +6.6, sameer2 +6.8, gcv +9.1) → test stack'lerde ayırt edici değil; Wall bizim bileşenlerle aynı sınıfta.
- 29 Kasım: v68a = rec(0.7·lgr(v32n) + 0.3·lgr(wall stack_all)) + genişletilmiş bölge dipte (src/make_v68.py; rec = v32c yumuşatması, doğrusal). v66a'dan 1−ρ 5.0e-4. Masaüstü. YENİ CV ADAYI (mix CV 0.952777 → ~0.95282).
- 29 Kasım: Samet 58 üye indirildi (ext/samet, fold aynı); test src/add_samet.py arka planda.
- 29 Kasım: dennis 'four refinements' son sürüm (0.95792) okundu: monya1 V12 (0.95792) + %6 clip'li fark (tarunsingh 0.95762 yönüne). Yeni bilgi yok; dosyası areeb793 ile aynı (v65b'nin tabanı).
- 29 Kasım: v68a YÜKLENDİ public 0.95397 (v66a 0.95394 → +3; CV +4.2e-5 ile tutarlı). CV YOLU EN İYİ: v68a. Final önerisi: v68a + v65b.
- 29 Kasım SAMET 58 ÜYE (src/add_samet.py): 10f_* 5 üye SIZINTILI (+7..+7.8), 3 sınırda (+2.0..+2.1). Temiz 47 ('ok', 10f/pl/pseudo hariç; cache/samet_ok.csv) stack'e: full +8.8 (5/5), clean +10.5 (5/5), clean+busya +9.1 (5/5); tüm 58: +9.1/+14.0/+12.7. BÜYÜK. Distill üyeleri gizli sızıntı riski → 'strict' (ok − distill) ayrıca. src/make_v69.py: v32 stack + samet → yeni stack, karışım + Wall + genişletilmiş bölge, nested kontrol (arka planda).
- 29 Kasım make_v69 sonucu: yeni stack CV ok(47) 0.952681 / strict(45, distill'siz) 0.952629 / v32 0.952602. KARIŞIM (Wall + genişletilmiş bölge, v68 tarifine göre): ok en iyi (stack 0.5, Wall 0.2) +4.1e-5, NESTED +3.2e-5 (4/5); strict nested +0.85 (3/5); stack ağırlığını artırmak tek başına (base) nested −0.8. → Kazancın çoğu 2 distill üyesinden; Samet defteri: "teacher ensemble soft targets", fold güvenliği belgelenmemiş → RİSKLİ.
- 29 Kasım: v69a = ok-stack %50 + Wall %20 + yumuşatma + genişletilmiş bölge (src/make_v69b.py; v68a'dan 1−ρ 3.3e-4). Masaüstü. Public testi: ≥+3 gelirse destekleyici; yoksa v68a kalır.
- 29 Kasım: v69a YÜKLENDİ public 0.95378 (v68a 0.95397 → −19). Samet ok-stack karışım kazancı (CV nested +3.2, çoğu distill üyelerinden) public'e TAŞINMADI → muhtemelen sızıntı/iyimser. REDDEDİLDİ. CV yolu: v68a. Final önerisi: v68a + v65b.
- 29 Kasım akşam CV FİKİRLERİ (src/cv_ideas29.py; ref v68 tarifi 0.952820): (B) 5 bileşen tam ağırlık ızgarası (1001) nested +0.80e-5 (3/5) → gürültü (seçimler st 0.2–0.4, gcv 0.3–0.4, Wall 0.2–0.4; sam2/g12 0); (B2) gcv'siz nested −7.5 (1/5) → gcv gerekli; eşit 5'li ortalama −1.9 (1/5); (A) Wall stack ÜYESİ: stack 0.952607 (+0.05), karışımda −0.2..−4.3 → hiçbiri v68a'yı geçmiyor. Sayfa taraması: yeni defter/dataset/konu yok. CV yolu doygun: v68a.
- 29 Kasım: busyaprime '124 voices' nested stack (ext/busya124, run 370833584; OOF 0.95211, corr st/wall/g12 0.995–0.997) v68a tarifine bileşen: her ağırlıkta zarar (w0.05 −0.9, w0.2 −4.7), nested 0 → işe yaramaz (18 Kasım kirderf kopyasıyla aynı sonuç). CV yolu v68a.
- 29 Kasım: Samet stack'i v68a tarifinde DÜŞÜK ağırlıkla (src/mix_samet_low.py): strict ws0.125 +0.33 (4/5), ws0.25 +1.47; ok ws0.125 +0.89 (5/5), ws0.25 +2.57 (5/5). Küçük; v69a (ok ws0.5) public −19 aldı. Açıklama: mathsonchain notu — Samet test tarafı OOF tarafına göre 2.4× fazla kayıyor (test tahminleri farklı yolla, ör. tam-veri refit) → OOF kazancı teste taşınmıyor. KULLANILMADI. Denenmemiş dürüst fikir kalmadı (bölge araması, kalıntı GBDT+ham özellik, kopya satır, meta-blender, eşit/ızgara ağırlık, yeni stack'ler hepsi kayıtlı). CV yolu: v68a.
- 29 Kasım: kullanıcı yarın yükleme YAPAMAYACAK → bugün son gün. Resmi son tarih: 30 Kasım 23:59 UTC (Overview Timeline). Final seçimi bugün yapılmalı: v68a + v65b.
- 29 Kasım KUTU DIŞI: orijinal 20k veriyle tam eşleşme train 0 / test 0 (6 sayısal kolonla da 0); adversarial validation train vs test AUC 0.5008 (dağılım farkı yok). Pseudo-label TE 17 Kasım'da denenmiş. Yeni yol yok; CV yolu v68a.
- 29 Kasım KUTU DIŞI TUR 2 (src/oob29.py, ref v68 0.952820): karıştırma uzayı probit −0.01 / rank −0.09; 5'li medyan −5.9; grup ofsetleri (kategori/kanal/kart/auth/cihaz/bayrak/saat/gün) hepsi −0.6..−4.2, hepsi birden −19 → karışım gruplar arası iyi kalibre; segment başına Wall ağırlığı nested −1.7. HEPSİ ZARAR.
- 29 Kasım: Wall members.csv: en etkili üyeler arasında Davut'un KENDİ 'lm_gpt2_seed2027' (TPU GPT-2, 32 alan sırası; çıkarılınca −5.7 puan) ve 'realmlp' (−5.8) — bizde YOK. Kaynak: davutkursun/s6e11-what-worked-what-didn-t-lb-0-9526 run 371931279 oof_bank.csv 137MB + test_bank.csv 53MB (sütunlar: lgb_raw, xgb_tuned, te_*, realmlp, lm_gpt2_seed2027). İndirme izni bekleniyor.
- 29 Kasım DAVUT BANKASI (ext/davbank, src/add_davbank.py): 9 üye, fold aynı, HEPSİ temiz (jump ≤+0.7), test-kayma oranı 0.75–0.94 (diğer üyeler gibi; Samet 2.4 idi). lm_gpt2_seed2027 OOF 0.95021, realmlp 0.95018. Stack: +lm+mlp +7.7e-5 (4/5), +lm +7.0, +hepsi +6.7. Karışım (v68 tarifi, src/v70_pick.py): ws0.375/ww0.3 +3.10e-5 (5/5); nested ızgara +3.6 (4/5); aynı ağırlıklarda eski stack +1.07 (3/5) → üyelerin net katkısı ~+2.
- 29 Kasım: v70a = stack(v32+Davut lm+mlp) %37.5 + Wall %30 + yumuşatma + genişletilmiş bölge (src/make_v70.py). v68a'dan 1−ρ 2.0e-4. Masaüstü. Public testi bekleniyor (v68a 0.95397).
- 29 Kasım: v70a YÜKLENDİ public 0.95394 (v68a 0.95397 → −3). CV +3.1 public'e taşınmadı (stack ağırlığını artırmak public'te iki kez zarar: v69a −19, v70a −3). v68a KALIYOR. FİNAL: v68a + v65b.
- 29 Kasım KUTU DIŞI TUR 3 (src/oob29b.py): v68a ağırlıkları sabit, Davut lm / realmlp / ikisi / glm_bag küçük doğrudan bileşen (0.02–0.15): en iyi +2.4 (3/5), nested lm −0.3, mlp −2.1, lm+mlp +1.7 (3/5), glmbag −1.2 → gürültü. CV yolu v68a'da doygun.
- 29 Kasım akşam TARAMA: YENİ areebbb 'LB 0.95794' (run 375726461, submission.csv 7.9MB; 0.95793'ün +1'i). Başka yeni defter/dataset/konu yok. Kutu dışı turlar (bölge/karıştırma uzayı/grup ofseti/segment ağırlık/Davut üyeleri/orijinal eşleşme/adversarial) hepsi sıfır veya public'te düştü.
- 29 Kasım: areeb794 indirildi (ext/pub792/areeb794.csv). v71b = areeb794 + son işlem (src/make_v71.py), Masaüstü. Beklenti ~0.95803.
- 29 Kasım: areeb794 ile areeb793 farkı 1−ρ 9e-7; v71b ile v65b farkı 9e-7 → pratikte AYNI dosya, beklenti v65b ±1.
- 29 Kasım: kullanıcı hedefi ilk 3. LB: 1 Jason Seol 0.97051, 2 Dharun 0.96857, 3 Weni 0.96639 ... 20. 0.95897; biz 0.95802 (~90.). İlk 3 farkı +0.008..+0.012 AUC; dürüst tavan CV ~0.9528 → bu skorlar public satırlarına uydurma (probing) olmalı. Öneri: v68a + v65b (özel tabloda karışma beklentisi).
- 29 Kasım: kullanıcı kararı — Kaggle grafik defteri (yöntem anlatımı: replay, bölgeler, Wall, sızıntı/test-kayma dersleri) YARIŞMA BİTİNCE hazırlanacak; yayını kullanıcı yapacak. GitHub da yarışma sonrası.
- 29 Kasım YUMUŞAK BÖLGE (src/soft_zone.py; 88 kutu × 5 itme, tam nested): her fold farklı kutu seçti, held-out −0.2/−4.2/−7.6/−0.8/+0.8 → NESTED −2.4e-5 (1/5). 4 fold'daki +1.2..+2.5 kazanç seçim iyimserliği. Model düşük-oranlı alanları zaten doğru sıralıyor. ZARAR.
- 29 Kasım YUMUŞATMA YENİDEN AYAR (src/smooth_retune.py, v68 OOF): mevcut λ (0.1/0.1/0.05) +16.2e-5 (5/5) ve ızgaradaki EN İYİ nokta (nested 4/5 fold aynısını seçti) → v68a tam CV 0.952981. Ek anahtarlar: card_age +0.8 (4/5), saat +0.5, kanal +0.4 → gürültü (card_age public'te v33b ile zaten nötr). Değişiklik yok.
- 29 Kasım YENİ MODEL token Naive Bayes (src/nb_tokens.py; 104 token türü: tam değer, int/dec, uzunluk, baştan 4/sondan 3 karakter; in-fold log-odds): düz NB OOF 0.89467 (corr 0.83, temiz), ağırlıklı NB (iç-OOF LR) 0.94932 (corr 0.991, temiz). Stack +nbw −0.1 (3/5), +ikisi −0.9; karışım bileşeni nested −1.2 / 0 → SIFIR. Bilgisi GLM/TE üyelerinde zaten var.
- 29 Kasım 'RECENTLY RUN' TAM TARAMA (~150 defter): incelenmemiş OOF'lu seriler bulundu: kiza123123 exp00–exp11 (+exp012/031–039 aynı seri olabilir; FM/DCNv2/2-way LR exp09 16MB, PLR-ResNet exp05 20MB, RealMLP/TabM exp06b 16MB, exact-digit-TE GLM-boost exp10 30MB, pbld-RealMLP/CB exp11 20MB, tabular ResNet exp035 8MB, TabM exp036 98MB), goutamsharma12 'generative-discriminative' (digit_transformer_disc, TabM k16, CatBoost, ResLGBM; 28MB), kanuriviveknag JAX NN (22MB), muhakabartay own models (48MB). İndirme izni bekleniyor.
- 29 Kasım YENİ BANKALAR (ext/nn29, src/add_nn29.py): kiza123123 exp05/06b/09/10/11 + goutamsharma12 (digit transformer, TabM k16, res LGBM/XGB, spline GAM, target-first LM) + kanuriviveknag JAX. Fold AUC deseni bizimkiyle aynı (fold2 en yüksek, fold4 en düşük). 21 üye temiz (jump ≤+0.9, kayma 0.54–1.01); elenen: catboost 0.935, exp06b_realmlp (OOF 0.929, kayma 0.25), 2way_logreg 0.936, 10f xgb. Stack +21: 0.952690 (+8.8e-5, 4/5). KARIŞIM SABİT AĞIRLIK (v68 tarifi): +1.34e-5 (5/5) [2.7 0.6 0.6 1.1 1.6].
- 29 Kasım: v72a = v68a tarifi, stack = v32 + 21 yeni üye, ağırlıklar AYNI (src/make_v72.py). Masaüstü.
- 29 Kasım: v72a YÜKLENDİ public 0.95395 (v68a 0.95397 → −2; CV +1.3). Gürültü düzeyi; kural gereği v68a KALIYOR. FİNAL: v68a + v65b.
- 29 Kasım BİRLEŞİK STACK (src/combo_all.py, sabit v68 ağırlıkları): v32+21 nn29+Davut lm/mlp (256 sütun) stack 0.952761 (+15.9e-5), karışım +2.08 (5/5); +Samet strict (301) stack 0.952785 (+18.3), karışım +2.42 (5/5). Son hak eşiği (+5, 5/5) altında → YÜKLENMEDİ. v68a kalıyor.
- 29 Kasım AĞIRLIK IZGARASI birleşik stack ile (src/combo_grid.py): nn+dv (Samet'siz) nested +7.46e-5 (5/5), hepsi +8.45 (5/5); her fold ws0.375/ww0.2 seçti (ızgara sınırı). UYARI: aynı tür hamle (stack ağırlığı ↑) public'te 2 kez düştü (v69a −19, v70a −3) → olası neden: gcv replay OOF'u gerçek test kalitesinden kötü → CV stack ağırlığını sistematik olarak fazla seviyor.
- 29 Kasım: v73a = birleşik stack (Samet'siz) %37.5 + Wall %20 (src/make_v73.py), Masaüstü. Son yükleme bilgi amaçlı: final seçimini etkilemez.
- 29 Kasım: rishabh 'Beginner to SOTA' V21 (0.95794+) okundu: areeb794 + %5 clip'li fark (dennis 0.95762 yönüne) + bölge 'parking'. Saf board ayarı; çıktı sadece submission.csv. CV'ye katkı YOK. Kullanıcı: v73a son hak için yedekte, başka bir şey çıkmazsa yüklenecek.
- 29 Kasım gcv-SABİT TESTİ (src/gcv_fixed.py): gcv payı 0.5'te SABİT, ağırlık sadece stack/sameer2/gstack arasında: nndv stack 0.375+sam2 0.125+g12 0 → +8.59 (5/5); stack 0.5 (sam2/g12 0) nested +10.68 (5/5, her fold seçti). → Kazanç gcv'yi azaltmaktan DEĞİL, goodpjw g12 + sameer2'yi bizim yeni stack'le değiştirmekten geliyor. 'gcv replay iyimserliği' hipotezi bu hamle için geçersiz.
- 29 Kasım: v74a = 0.375 birleşik stack + 0.125 sameer2 + 0.5 gcv, Wall 0.2 (src/make_v74.py), Masaüstü. Son hak için v73a yerine ÖNERİLEN aday (gcv payı v68a ile aynı).
- 29 Kasım DETAYLI KARŞILAŞTIRMA (src/cmp_73_74.py; OOF tam tarif = fold-içi yumuşatma + genişletilmiş bölge): v68a 0.952981; v73a 0.953038 (+5.6, 5/5); v74a 0.953056 (+7.4, 5/5). Bootstrap (200): v73a +3.1 [−0.4..+7.0] P=0.93; v74a +4.9 [+1.3..+8.5] P=0.98. %20 public simülasyonu: public fark sd ≈4.4e-5 → v70a −3 / v72a −2 GÜRÜLTÜ içinde; v69a −19 (~4σ) gerçek başarısızlık. Test/OOF hareket oranı v73a 0.68, v74a 1.19 (normal). ÖNERİ: son hak v74a; public 0.95390'ın altına düşmezse CV yolu finali v74a.
- 29 Kasım İNCE IZGARA (src/fine_grid.py, ref v68 tarifi): her fold ızgara sınırını seçti (stack max, sam2 0, Wall 0.1): nndv gcv0.5 stack0.5 Wall0.1 +11.1 (5/5; v74'e göre +2.6); all (Samet strict dahil) gcv0.5 +12.4 (+3.8 vs v74); gcv0.4 stack0.6 +13.4. Samet strict üyelerinin test kayması 0.31–0.98 (temiz). Not: final seçimi sadece yüklenmiş dosyalardan yapılabilir → son yükleme = yeni CV finalinin tek şansı.
- 29 Kasım SON ADAYLAR (src/make_final_cands.py; C sweep: 0.03 en iyi, değişmedi): tam tarif OOF CV — v68a 0.952981; v74a 0.953056 (+7.4); v75a ('all' stack 0.5 + gcv 0.5, Wall 0.1) 0.953086 (+10.5, 5/5); v76a ('all' 0.4 + sam2 0.1 + gcv 0.5, Wall 0.15) 0.953073 (+9.2, 5/5). Bootstrap: v74a +5.0 [1.5..8.5] P0.97; v75a +7.5 [2.0..12.7] P0.98; v76a +7.1 [3.0..10.9] P1.00; v76a>v74a P0.99. Test/OOF hareket oranı v75a 0.78, v76a 0.96. ÖNERİ: son hak v76a (en dar aralık, en kararlı). Masaüstü v75a/v76a.
- 29 Kasım kalan bankalar: muhakabartay 'own models only' 6 üye (glm_art/boost/keys/tok, lgb_l4, realmlp_emb; 48MB; ieemai aynı kopya), hongbotrn 'stage-2' NN_RAW / NN_TE / BAND_CB (parquet 29MB). sidhaarthshree sadece OOF (test yok) → kullanılamaz; evgendvorkin/tudorbeloiu/next2060 çıktısız. İndirme izni bekleniyor.
- 29 Kasım muhakabartay 6 + hongbotrn 3 (ext/nn29b, src/add_nn29b.py): hepsi temiz (jump ≤+1.0, kayma 0.63–0.96; glm_boost OOF 0.95092, glm_tok 0.95083). Birleşik stack'e (310 sütun) eklenince 0.952782 = önceki 0.952785 → KATKI YOK (bilgi zaten var). v76a son hak adayı olarak kalıyor.
- 29 Kasım akşam TARAMA: rishabh 'Beginner to SOTA' 0.95798 (yeni sürüm), 'Minimal Essential SOTA Pipeline LB 0.95798' (yeni). Samet tartışması: 300+ üye stack CV +0.00030 → LB +0.00028 (büyük stack'te CV-LB birlikte hareket ediyor; v76a yaklaşımını destekliyor); teknik: probit-rank üye dönüşümü + |corr|≥0.9995 ayıklama → src/probit_stack.py ile test ediliyor.
- 29 Kasım probit-rank üye dönüşümü (Samet tekniği) bizim 301-üye stack'te: 0.952758 (−2.7, 3/5); +ayıklama (272 üye) 0.952753 (−3.2) → logit üyeler daha iyi. Değişiklik yok; v76a son hak adayı.
- 29 Kasım v76a İNCE AYAR (src/v76_tune.py): yumuşatma λ yine (0.1/0.1/0.05) seçildi (4/5); bölgeler +5.7 katkı; %10 dilim sam2/g12/bölünmüş ve Wall 0.1–0.2 farkları ±0.5 (gürültü); sadece stack 0.5 (sam2 yok) +1.3 (5/5) = v75a yönü, çeşitlilik için alınmadı. v76a AYARLI ve SON.
- 29 Kasım: LR meta-blender (5 bileşen, nested, src/meta5.py) v76a'ya göre −6.3..−6.9 (0/5; log-loss eşit ağırlık veriyor). Torbalı stack (6 × %70 üye, src/bag_stack.py) 0.952763 vs tek stack 0.952785 (−2.2, 2/5) → tek tam stack daha iyi (önemli üyeler bazı torbalarda eksik). v76a değişmedi.
- 29 Kasım akşam TARAMA 2: YENİ yekenot 'RealMLP · PyTabKit' sürümü (run 375782852, 44 dk önce; public 0.95163; oof_preds.csv 19.9MB + submission 8.6MB). Elimizdeki yk_tab_v16 OOF 0.95031. Diğer: yeni dataset/konu yok. İndirme izni bekleniyor.
- 29 Kasım yekenot RealMLP yeni sürüm (ext/yk_tab_v29): OOF 0.95039 vs elimizdeki v16 0.95031, korelasyon 0.998 → pratikte AYNI model; public 0.95163 yeni değil, model aynı. Stack'e katkı beklenmez; eklenmedi. v76a son aday.
- 29 Kasım AİLE STACK'LERİ (src/family_stacks.py): LM 0.952070 (21 üye), NN 0.951025 (31), ağaç/GLM 0.952539 (249); v76a'ya ek bileşen olarak: LM nested +0.02, NN −1.9, ağaç −2.0 → SIFIR. Tek büyük stack aileleri zaten doğru tartıyor. v76a son aday.
- 29 Kasım akşam TARAMA 3: dhananjayk2609 'Part 3 Final Blend LB 0.953' YENİ ÇALIŞMA (run 374678988, 47 kaynak; 18_wide_stack_oof/test + 18_wide_mix_oof/test ≈16MB). 15–19 Kasım'da eski sürümü 'dk' olarak denenmişti (nested 0.95260, g12 ile 0.9988). areebbb 'Small Rank Shift 0.95799' = board (n32_* dosyaları). İndirme izni bekleniyor.
- 29 Kasım dhananjay yeni çalışma (ext/dk29; 257 üye Newton LR stack, OOF 0.952596, 27 Kasım): bizim birleşik stack ile corr 0.9961, g12 ile 0.9985 → v76a'da bileşen olarak −2.0..+0.15 → SIFIR. v76a son aday.
- 29 Kasım: v76a YÜKLENDİ (SON HAK) public 0.95396 (v68a 0.95397 → −1, gürültü sd≈4.4). Kural (≥0.95390) sağlandı + CV +9.2 (5/5, bootstrap %100) → FİNAL: v76a (CV yolu) + v65b (public 0.95802). Kullanıcı Submissions'ta elle seçecek.
- 29 Kasım: KULLANICI FİNAL SEÇİMİNİ YAPTI: v76a + v65b (Submissions'ta işaretlendi). Yarışma sonrası: private sonuçlara bakış, grafikli Kaggle defteri (kullanıcı yayınlayacak), GitHub (src/, RESUME.md, kaggle_notebook/, README; data/ext/oof/subs/cache/.venv hariç).
- 30 Kasım: v75a / v77a ('all' 0.6 + gcv 0.4, Wall 0.1) vs v76a: CV +1.33 (5/5) / +1.31 (3/5); bootstrap v75a +0.5 [−0.8..+1.9] P0.71, v77a −0.6 P0.32 → v76a üstüne anlamlı kazanç YOK (CV doygun). Bugün 10 yükleme hakkı var. Gece taraması: 0.95799 board defterleri (areebbb Small Rank Shift, mzishran Fine-Tuning Rank Corrections, Public Reference and Holdout Blend), dennis 0.95797; discussion 'One idea at a time' (0.95257 tavan, yeni bilgi yok).
- 30 Kasım: 0.95799 board dosyaları indirildi (ext/pub799): areeb799 = mzish799 (1−ρ 4e-7), areeb794'ten 5.3e-3 farklı ('small rank shift'); dennis797 = areeb794 (6e-6). areeb799'da bölge satırları %9.5'e kadar çıkıyor (dipte değil). v78b = areeb799 + son işlem (src/make_v78.py), Masaüstü.
- 30 Kasım: v78b YÜKLENDİ public 0.95809 (areeb799 +10). EN İYİ public. FİNAL: v76a + v78b (kullanıcı public seçimini v65b'den v78b'ye çevirmeli).
- 30 Kasım CODE TARAMASI (CV için): yeni defterlerin hiçbirinde OOF yok (augustindinh blend, kalidenaiarys 'Public Reference and Holdout Blend' = mirza_reconstructed + submission, pablodiegoo starter, ngoxuanhau S12 ensemble, luthfimuthathohirin forensics). En yüksek public hâlâ 0.95799 (bizde v78b 0.95809). CV yoluna yeni kaynak YOK.
- 30 Kasım: v78b'de genişletilmiş bölgenin ekstra 2,629 satırı %5.8–10.6 pct'de (dipte değil). v79b = v78b + genişletilmiş bölge dipte (src/make_v79.py), Masaüstü. Kalan hak 9.
- 30 Kasım: v79b YÜKLENDİ public 0.95809 (= v78b; genişletilmiş bölge public'te nötr). v78b kalıyor. FİNAL: v76a + v78b. Kalan hak 8.
- 30 Kasım sınıf ağırlıklı stacker (src/cw_stack.py): pos ağırlık 3 → 0.952782 (−0.3), 10 → 0.952692 (−9.3) → ağırlıksız LR en iyi. Değişiklik yok.
- 30 Kasım BÖLGEYE GÖRE KARIŞIM (src/region_blend.py; üst %5/10/20'de farklı ağırlık, nested): en iyi (üst %10, stack 0.6 / sam2 0.1 / gcv 0.3, Wall 0.25) in-sample +2.3, NESTED +1.37 (4/5, fold1 −3.3) → gürültü sınırında; eşik +5'in altında. v76a kalıyor.
- 30 Kasım SEKTÖRE GÖRE EN İYİ DOSYA (src/sector_pick.py; v68a/v74a/v75a/v76a, nested): merchant_category −4.1 (0/5), kanal +0.8 (4/5), kart tipi −1.9 (0/5), cihaz −4.1 (0/5), bayrak sayısı +1.6 (4/5) → gürültü/zarar. v76a kalıyor.
- 30 Kasım: areebbb V32 (0.95799) okundu: 0.95798 kaynağa karşı 0.95794 dosyasına doğru orta bölgede %16'ya kadar kırpılmış fark çekme (board ayarı); yeni 'support' kuralı 7 satır → atılmış. CV'ye test edilebilir yeni kural YOK.
- 30 Kasım TARAMA: yeni yok (sadece 'Suzume_Credit Card Fraud2' 0.94813 tek model; en yüksek public 0.95799; yeni dataset yok; discussion yeni konu yok). Final v76a + v78b.
- 30 Kasım TARAMA (12 saat kaldı): YENİ kalidenaiarys 'independent fold check 0.95801' (run 376174638; submission 7.8MB; rishabh98_replay, pairwise/gpdvae ara dosyaları, OOF yok) → public adayı. asteriospanoras 'Will the Top Survive Private?' 0.95799 (submission_cv / cv_backed dosyaları, OOF yok). Dataset: Asterios 'Public Board Files (pinned)' güncel (board dosyaları). Discussion yeni konu yok (reklam). İndirme izni bekleniyor.
- 30 Kasım: kali801 indirildi (ext/pub799/kali801.csv). v80b = kali801 + son işlem (src/make_v80.py), Masaüstü.
- 30 Kasım: kali801 ile areeb799 farkı 1−ρ 4e-8 → AYNI dosya (0.95801 vs 0.95799 farkı sadece küçük sıra değişimi). v80b = v78b (1−ρ 4e-8); beklenti 0.95809±1.
- 30 Kasım: v80b YÜKLENDİ public 0.95809 (= v78b). v78b kalıyor. FİNAL: v76a + v78b. Kalan hak 6.
- 30 Kasım PUBLIC devam yönü (src/make_v81.py): d = L(areeb799) − L(areeb794) (+5 public getiren adım), %98.5 clip. v81b = post(L799 + 0.5d) (1−ρ vs v78b 3.6e-5), v82b = post(L799 + 1.0d) (1.3e-4). Masaüstü. Plan: önce v81b; v78b'yi geçerse v82b.
- 30 Kasım: v81b YÜKLENDİ public 0.95809 (= v78b; yarım adım devam nötr) → v82b yüklenmedi. FİNAL: v76a + v78b. Kalan hak 5.
- 30 Kasım TARAMA: yeni ahmednourallah 'Verified Zero-Fraud Regions' (≥750 satır & 0 fraud ikili hücreler, testte 33.6k satır park; OOF yok). Nested test (src/cell_zones30.py, hücreler 4 fold'da aranıp 5.'de uygulandı, v76a üstüne): minrows 600 −299e-5, 1200 −182e-5, 2400 −63e-5 (hepsi 0/5); tutulan fold'da park edilen satırlarda 13–54 gerçek fraud → seçim hatası, ZARARLI. kalidenaiarys 0.95801 = zaten indirilen kali801. Discussion/Datasets yeni şey yok. FİNAL değişmedi: v76a + v78b.
- 30 Kasım KUTU DIŞI TUR (v76a OOF 0.953073 üstüne, hepsi nested): (1) İKİLİ anahtar hedef kodlaması (src/pair_te30.py, 60 sayısal ikili, TE diğer fold'lardan) en iyi +1.3 (4/5), çoğu 0 → SIFIR. (2) İKİLİ anahtar tahmin yumuşatması (src/pair_smooth30.py, 18 kolon, ~110 ikili, etiketsiz) en iyi card_age&kanal +1.15 (4/5) → SIFIR. (3) İKİ AŞAMALI stack (src/two_stage30.py/30b.py; 301 üyeli LR yalnız stage-1 üst %q'da eğitilip o bölgeyi yeniden sıralıyor): üst %5/10/20 +0.6/−0.3/+0.9; üst %30/50/70 +1.3/+1.6/+1.6; NESTED +1.06 (4/5). (4) Bölge satırları olmadan eğitilen stack +0.56 (4/5). → Tutarlı ama küçük (+1–1.6), +5 eşiğinin çok altında. v76a DEĞİŞMEDİ. FİNAL v76a + v78b.
- 30 Kasım TARAMA (9 saat kaldı): ahmednourallah v7 'Verified Zero-Fraud Regions | LB 0.95819' (taban mzishran 0.95799 + genişletilmiş bölge + 89 ikili ≤-hücre, ≥750 satır & 0 fraud; testte toplam 33.6k satır park). Tarif aynen kuruldu (src/cell_zones30b.py, ≤-yüklemler, 4137 çift): NESTED −221e-5 (0/5; tutulan fold'da park edilen 29k satırda 41 fraud, v76a bunları %69–87 dilimde sıralıyor). Aynı hücreler TÜM etiketlerle seçilince (sızıntılı) +21..+26 (5/5) = public +20 ile birebir → public kazancı seçim iyimserliği; private'ta zarar beklenir. KULLANILMADI. areebbb 'Fraud by a Hair 0.95801' (V42) = aynı zincirin +2'si (kali801 gibi), gerek yok. Discussion yeni yok. FİNAL v76a + v78b.
- 30 Kasım TARAMA (8 saat kaldı): yeni georgymamarin 'When Higher AUC Finds Less' güncellemesi (analiz/grafik, OOF/submission yok); kalidenaiarys 0.95801 yeniden çalıştırılmış (aynı skor). Datasets/Discussion yeni yok. FİNAL v76a + v78b.
- 30 Kasım TARAMA (8 saat kaldı, 2): yeni 'What Worked, What Didn't' (0.95105, tek model yazısı), 'Credit Card Fraud Ranking Lab' (skorsuz) — düşük seviye, katkı yok. Datasets değişmedi. FİNAL v76a + v78b.
- 30 Kasım TARAMA (7 saat kaldı): Code/Discussion/Datasets yeni yok. FİNAL v76a + v78b.
- 30 Kasım KUTU DIŞI (7 saat kaldı): (1) KOŞULLU PARK (src/cond_park30.py; hücre satırı yalnız v76a fold-içi yüzdeliği < p ise park): p<0.1 0, p<0.2 −0.2, p<0.5 −5.5; NESTED −0.5 (0/5) → v76a o satırları zaten dipte, kazanç yok. (2) KÜÇÜK KAZANÇLAR BİRLEŞİK (src/combo_small30.py): iki aşamalı stack (üst %30/%50) + card_age&kanal yumuşatma λ: en iyi q0.7 λ0.2 +2.67 (4/5), q0.7 λ0.1 +2.37 (5/5); NESTED +2.19 (4/5) → +5 eşiğinin altında, public'te ölçülemez (gürültü ±4.4); v76a kalıyor. (3) PUBLIC: v83b = v78b + 9.9k hücre satırı (src/make_v83.py, Masaüstü; 1−ρ 0.0127). Public'i artırabilir ama nested −221 → private'ta zarar beklenir; FİNAL İÇİN ÖNERİLMEZ. FİNAL v76a + v78b.
- 30 Kasım: kullanıcı kararı — v83b YÜKLENMEYECEK. FİNAL v76a + v78b.
- 30 Kasım: düzeltme — kullanıcı yanlış butona basmış; v83b public denemesi için YÜKLENECEK (finalde seçilmeyecek).
- 30 Kasım: v83b YÜKLENDİ public 0.95785 (v78b 0.95809 → −24). Hücre parkı public'te de ZARARLI (nested −221 ile aynı yön; defterin 0.95819'u taban/zincir farkından). FİNAL v76a + v78b.
- 30 Kasım: v84a (src/make_v84.py) = v76a + iki aşamalı 'all' stack (üst %30, γ1, ölçek hizalı) + card_age|kanal yumuşatma λ0.1. OOF 0.953097 (+2.37, 5/5); ızgara nested +2.19 (4/5); bootstrap +3.15 [+1.55..+4.77] P=1.00; test 1−ρ 1.5e-5, OOF 2.4e-5 → kayma oranı 0.62 (normal). Masaüstü. Public kontrolü: v76a 0.95396; ≥0.95392 gelirse finalde v76a yerine düşünülebilir.
- 30 Kasım: v84a YÜKLENDİ public 0.95394 (v76a 0.95396 → −2, gürültü içinde; eşik ≥0.95392 SAĞLANDI). CV +2.37 (5/5), nested +2.19, bootstrap P=1.00 → FİNAL: v84a (CV yolu) + v78b (public yolu). Kullanıcı Submissions'ta v76a yerine v84a'yı işaretlemeli.
- 30 Kasım BÜYÜK BULGU: stack düzenlemesi. İki aşamalı stack varyantlarında (src/ts_variant30.py, ts_eval30.py) C büyüdükçe karışım iyileşti; kontrol: TEK stack (bölgesiz) C=1 → karışımda v76a'ya +8.28 (5/5), v84a'ya +5.93 (5/5); 30 ayarlık nested her fold C1'i seçti (+6.27 vs v84a, 5/5). Stack tek başına C1'de biraz KÖTÜ (0.952671 vs 0.952785) → kazanç karışım içinde tamamlayıcılık. Samet'siz (nndv) C1: v76a'ya +6.1 (4/5) → Samet kaynaklı değil.
- v85a (src/make_v85.py) = v76a tarifi, 'all' stack C=1 (tam veri refit) + card_age|kanal λ0.1. OOF 0.953156 (+8.28, 5/5); bootstrap +10.94 [+6.25..+15.55] P=1.00; %20 public sim +10.6 sd 5.8 P(düşüş)=0.04. TEST kayma oranı 0.32 (stack 0.36) → testte hareket OOF'un ~1/3'ü (fold içi stack'ler 560k, refit 700k + test üyeleri refit). Public kontrolü gerekli: v76a 0.95396; ~0.9540+ gelirse kazanç taşınıyor.
- 30 Kasım: v85a YÜKLENDİ public 0.95384 (v76a 0.95396 → −12; sim beklentisi +10.6 sd 5.8, P(düşüş)=0.04). → C=1 kazancı TESTE TAŞINMIYOR (v69a/v70a ile aynı desen: stack'in gcv/Wall ile ilişkisini değiştiren hamleler CV'de iyi, public'te kötü; olası neden gcv replay OOF'u). v85a REDDEDİLDİ. FİNAL: v84a + v78b.
- 30 Kasım TEŞHİS (src/gcv_diag30.py): stack değişiklikleri 3 karışımda (v76a'ya göre): C1 stack → sadece stack −8.9 (1/5), gcv'siz +4.8 (3/5), tam +7.5 (5/5); v84 iki aşamalı → −1.1 / +1.1 / +1.6. Korelasyon gcv ile 0.9922→0.9889 (C1). SONUÇ: C1 kazancı yalnız gcv/Wall'dan uzaklaşmaktan → public reddetti (v85a −12). YENİ KURAL: değişiklik 'sadece stack' ve 'gcv'siz' karışımda da zararsız olmalı. card_age|kanal yumuşatma bu kuralı geçiyor: stack-only +0.7, gcv'siz +0.7..+0.85, gcv tek +0.9..+1.3, tam +0.8..+1.15 (hepsi 4/5) → sağlam ama küçük. v84a ≈ v76a + ~0.7 sağlam. FİNAL v84a + v78b.
- 30 Kasım ÇOKLU ANAHTAR (src/multi_key30.py, v84a tarifi üstüne, 3-test kuralı): 13 ikili/üçlü anahtar × 3 λ; yalnız hour|device λ0.1 geçti (stack +0.68, gcv'siz +0.82, tam +0.89, hepsi 4/5); ikinci turda geçen yok. Kategori-kaba anahtarlar (card_age|auth, hour|auth, age|channel) −4..−60 → yumuşatma kırılgan; 39 seçenekten seçilen +0.9 büyük olasılıkla gürültü seviyesinde. Yeni dosya YAPILMADI. FİNAL v84a + v78b.
- 30 Kasım TARAMA (6 saat kaldı): yeni 'SOTA Stack + Honest Baseline Checks' 0.95798 (rishabh kopyası, board zinciri), gbdt-v1.2 0.9456. Discussion/Datasets yeni yok. FİNAL v84a + v78b.
- 30 Kasım KUTU DIŞI (scratchpad kshrink.py): card_age|channel yumuşatmada shrinkage k (0.25..100) × λ (0.1..0.3), 3-test kuralı vs v84a → hiçbiri geçmedi (en iyi k3 λ0.15: +0.07/+0.18/+0.35, 3/5). Büyük k zararlı. Değişiklik yok; FİNAL v84a + v78b.
- 30 Kasım TARAMA (4 saat kaldı): Code'da yeni yok (cartoonistbeard 'Do not Copy' yeni sürüm 0.95791 < v78b; evgendvorkin Wide LM OOF 0.952766 < bizim). Discussion: PriorStates 'One idea at a time' yazısı (OOF 0.9526, bilinen GLM boost + LM üyeler; yeni bilgi yok). Datasets değişmedi.
- 30 Kasım KUTU DIŞI (scratchpad medsmooth.py): grup ORTANCASINA/çeyreğine doğru yumuşatma (ortalama yerine) 3-test'i geçmedi (en iyi q0.25: +0.14/+0.17/+0.34, 3/5). hour|device λ0.1 yine geçen tek şey (+0.68/+0.82/+0.89, 4/5) ama public gürültüsünden çok küçük → dosya yok. FİNAL v84a + v78b.
- 30 Kasım: v86b = 0.9·logit-rank(v78b) + 0.1·logit-rank(v84a), bölge satırları v78b sırasıyla dipte (src/make_v86.py), Masaüstü. 1−ρ vs v78b 2.1e-4. Public deneme: CV stack'i board dosyasına eklemek. Beklenti: public hafif düşüş olabilir; private bilinmez. FİNAL şimdilik v84a + v78b.
- 30 Kasım: v86b YÜKLENDİ public 0.95792 (v78b 0.95809 → −17). %10 CV stack'i board dosyasını public'te bozuyor (sadece 1−ρ 2e-4 farkla −17 → board sıralaması public'e sıkı uymuş). REDDEDİLDİ. FİNAL v84a + v78b.
- 30 Kasım 21:32 UTC TARAMA (2,5 saat kaldı): Code'da son 2 saatte yeni defter yok. FİNAL v84a + v78b.

## YARIŞMA BİTTİ — PRIVATE SONUÇ (1 Aralık)
- Seçili: v76a (private 0.94924, public 0.95396) + v78b (private 0.94589, public 0.95809). Final skor 0.94924 → 385. / 3769 (~ilk %10). 1. Millky 0.95019, 3. 0.95006.
- CV yolu (a) private 0.9488–0.9493; board yolu (b) private 0.9449–0.9476 → board dosyaları public'e uydurulmuştu, private'ta ~0.0035 çöktü. CV yolu bizi kurtardı.
- En iyi private gönderimlerimiz: v70a 0.94931, v69a 0.94930, v76a 0.94924, v84a 0.94923, v85a 0.94916, v68a/v72a 0.94913. (v69a/v70a public'te düşük olduğu için reddedilmişti; farklar gürültü düzeyinde.)
- Board içinde: v48b 0.94757 (en iyi b; %20 xiffly karışımı), v78b 0.94589, v83b 0.94498 (hücre parkı yine zararlı). v86b (%10 v84a karışımı) private 0.94645 > v78b 0.94589 → CV karışımı private'ta işe yaradı, public'te zarar gösteriyordu.
- 1 Aralık: TÜM 81 gönderimin public/private skorları toplandı (kaggle_notebook/writeup/submissions.csv). Spearman(public, private) = −0.87. En iyi private v6_fixed 0.94955 (~90. sıra olurdu); 11 tek-değişiklik adımının 10'unda public/private zıt yönde. NOT: v83b'nin public'i aslında 0.95485 (önceki not 0.95785 yanlıştı).
- 1 Aralık: Kaggle defteri 'S6E11 | 81 submissions: public vs private' GİZLİ yüklendi (kaggle CLI 2.2.5 .venv'e kuruldu, kernels push): https://www.kaggle.com/code/emreobanmm/s6e11-81-submissions-public-vs-private — Kaggle'da hatasız çalıştı (28 sn). Kaynak: kaggle_notebook/writeup/build_notebook.py. Kullanıcı onayıyla herkese açılacak.
- 1 Aralık: defter kontrol edildi (filigran/AI ibaresi YOK), metin düzeltmeleri (abartılı iddialar yumuşatıldı, teşekkür listesi kullanılanlarla sınırlandı) + 2 yeni grafik (adım farkları çubuk grafiği, 'public'e göre seçseydim' çizgisi). Sürüm 3 Kaggle'da hatasız, hâlâ GİZLİ.
- 1 Aralık: Kaggle defteri HERKESE AÇILDI (sürüm 4, kullanıcı onayıyla): https://www.kaggle.com/code/emreobanmm/s6e11-81-submissions-public-vs-private . Sıradaki: GitHub yüklemesi (src/, RESUME.md, kaggle_notebook/, README; data/ext/oof/subs/cache/.venv hariç).

## GitHub yüklemesi (2026-12-01)
- Depo açıldı (herkese açık): https://github.com/1Memre/kaggle-s6e11-credit-card-fraud
- İçerik: src/, kaggle_notebook/, RESUME.md, README.md (242 dosya). data/ext/oof/subs/cache/.venv yok.
- Commit e-postası GitHub noreply adresi (gmail paylaşılmadı).
