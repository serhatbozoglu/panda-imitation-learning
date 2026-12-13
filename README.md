# Panda Imitation Learning

İnsan gösterimleriyle robot eğitimi: robosuite ve MuJoCo simülasyonunda bir Franka Panda.

Bir robota iş öğretmek ne kadar sürer? Kod yazarak değil, göstererek.

Bu projede simülasyondaki bir Franka Panda robot kolunu klavyeyle kullandım, küpü nasıl kaldırdığımı ona 50 kez gösterdim ve öğrenmesini izledim. İlk denemeler tam bir hayal kırıklığıydı. Sonunda robot küçük bir üretim hücresini tek başına çalıştırdı, ben de kenardan izledim.

![Robot çalışıyor, insan izliyor](docs/images/production_cell.gif)

*Robot parçaları benden öğrendiği hareketle kavrıyor. Görüntü hızlandırılmıştır.*

## Kısaca sonuçlar

- **50 ders, yaklaşık 15 dakika gösterim:** robot hiç görmediği sahnelerin **%82'sinde** küpü kaldırdı.
- **Küpü alıştığı alanın dışına koyunca** başarı **%44'e** düştü.
- **Takıldığı 20 yerde kontrolü devralıp düzelttim** (yaklaşık 4 dakika): geniş alanda **%65'e**, alıştığı alanda **%93'e** çıktı.
- **Üretim hücresinde** üç ayrı eğitimin üçü de 90 parçanın 90'ını yerleştirdi.
- **Elle yazılmış klasik program hâlâ daha iyi:** aynı testlerde %100 ve daha hızlı.

Bunların hepsi simülasyon sonucu. Gerçek bir robotta denenmedi.

## Neler denedim?

### 1. İlk yöntem: gördüğünü kopyala

En basit fikirle başladım: robot duruma baksın, o anda benim ne yapacağımı tahmin etsin (*behavior cloning*). 1, 5 ve 10 dersle eğittim; her birini 50 sahnede denedim. Sonuç üçünde de **sıfır**.

Eğitim grafiği gayet güzel görünüyordu ama robot küpe ulaşamıyordu. Muhtemel neden, her adımdaki küçük hataların birikmesi ve robotun kendini hiç görmediği bir yerde bulmasıydı.

### 2. İkinci yöntem: aynı dersler, başka bir bakış

Aynı 10 dersle 19 farklı ayar denedim. İki değişiklik birlikte işe yaradı:

- Robot küpün masadaki yerini değil, **eline göre nerede olduğunu** görüyor.
- Tek bir hareket yerine **sonraki 0,8 saniyenin tamamını** planlıyor (*action chunking*).

Bir de eğitim sırasında girdilere biraz gürültü ekledim ki küçük sapmalarda şaşırmasın. Denemelerden bazıları:

| Robot ne görüyor? | Tahmin / uygulanan adım | Gürültü | Başarı |
|---|---|---|---|
| Masadaki konum | 1 / 1 | yok | 0/63 |
| Ele göre konum | 1 / 1 | var | 1/63 |
| Masadaki konum | 16 / 8 | var | 0/63 |
| Ele göre konum | 16 / 8 | yok | 5/63 |
| Ele göre konum | 16 / 8 | var | 19/63 |
| **Ele göre konum** | **16 / 16** | **var** | **35/63** |
| Ele göre konum | 32 / 16 | var | 30/63 |

Kazananı bu sahnelere bakarak seçtiğim için 35/63 iyimser bir sayı. Aşağıdaki sonuçları bu yüzden hiç kullanmadığım ayrı test sahnelerinde ölçtüm.

| İlk yöntem, 10 ders | İkinci yöntem, 50 ders |
|---|---|
| ![İlk yöntem başarısız](docs/images/first_method.gif) | ![Öğrenmiş robot](docs/images/taught_robot.gif) |

### 3. Kaç ders gerekiyor?

![Ders sayısına göre başarı](docs/images/learning_curve.png)

Tek ders hiçbir işe yaramadı. 5 ile 10 ders arasında fark göremedim. Gelişme 20 dersten sonra belirginleşti. Küçük bir not: ders verdikçe ben de ustalaştım, yani artışın bir kısmı ders sayısından değil, derslerin kalitesinden gelebilir.

### 4. Öğretmen mi, öğrenci mi, program mı?

Robotun sınandığı 20 sahnede ben de yarıştım.

![İnsan, robot ve program](docs/images/human_robot_program.png)

Öğrenci bana yaklaştı ama masaya daha çok çarptı. 20 sahne, aramızdaki farkın kesin olduğunu söylemek için az. Asıl kazanan elle yazılmış programdı: bu kadar basit bir görevde kural yazmak hâlâ çok iyi bir çözüm.

### 5. Robot takılınca

Derslerde küp hep masanın ortasındaki 6×6 cm'lik alandaydı. Alanı 44×44 cm'ye çıkarınca robot bocaladı. Ben de takıldığı anlarda kontrolü alıp işi bitirdim, sonra robotu bu düzeltmelerle yeniden eğittim.

| Düzeltmelerden önce | 20 düzeltmeden sonra |
|---|---|
| ![Önce](docs/images/before_corrections.gif) | ![Sonra](docs/images/after_corrections.gif) |

![Düzeltmelerin etkisi](docs/images/corrections.png)

Üç eğitim arasında fark büyük (%52 ile %86 arası); yukarıdaki görüntü en iyisinden. Aynı alanda 20 normal ders versem aynı sonucu alır mıydım, onu denemedim.

### 6. Üretim hücresi

Bant parçaları getiriyor, robot iki tepsiye diziyor. Arka arkaya üç iş emri var: renge göre ayır, iki set hazırla, acil siparişi yetiştir. Aralarında yeni ders yok.

![Üretim hücresi sonuçları](docs/images/cell_results.png)

Yalnızca **kavrama** benden öğrenildi. Tepsi seçimi, taşıma ve yerleştirme programlanmış. Robot bir parçayı en çok üç kez deneyebiliyor; ilk denemedeki başarısı %94.

## Kendiniz deneyin

Gerekenler: ekranı olan bir bilgisayar, Git ve [uv](https://docs.astral.sh/uv/getting-started/installation/). NVIDIA ekran kartı zorunlu değil; yoksa eğitim işlemcide çalışır. Projeyi yalnızca Ubuntu'da denedim. Windows ve macOS'te çalışabilir ama test etmedim.

```bash
git clone https://github.com/serhatbozoglu/panda-imitation-learning.git
cd panda-imitation-learning
uv sync
uv run pytest -q
```

Robotu hemen görmek için (programlanmış kontrol, eğitim gerekmez):

```bash
uv run python scripts/showcase.py            # robot küpü kaldırıyor
uv run python scripts/cell.py --programmed   # üretim hücresi
uv run python scripts/teleop.py              # robotu siz kullanın
```

> Bilgisayarınızda ROS kuruluysa `uv run` yerine `./ll` yazın (`./ll pytest -q`). ROS'un Python paketlerinin karışmasını önler.

### Kendi robotunuzu eğitin

```bash
uv run python scripts/teach.py        # 1. ders verin
uv run python scripts/dataset.py      # 2. kayıtları kontrol edin
uv run python scripts/train.py        # 3. eğitin, grafiği canlı izleyin
uv run python scripts/autonomous.py   # 4. robotu tek başına izleyin
```

| Tuş | Görev |
|---|---|
| W A S D | ileri, sol, geri, sağ |
| R / F | yukarı / aşağı |
| Q / E | eli döndür |
| Boşluk | kıskacı aç / kapat |
| Shift | yavaş ve hassas |
| Y / N | dersi sakla / sil |
| Backspace | yeni sahne |
| Esc | acil durdurma |
| Fare | kamera |

En az 20 ders verin ve hep aynı sırayı izleyin: üstüne gel, hizala, alçal, kavra, kaldır.

Ders vermeden denemek isterseniz programın gösterdiği dersleri kullanabilirsiniz:

```bash
uv run python scripts/record_scripted.py --demos 50
uv run python scripts/train.py --source scripted
```

### Ölçün ve karşılaştırın

```bash
# CHECKPOINT yerine train.py'nin yazdığı policy.pt yolunu koyun
uv run python scripts/evaluate.py --split test --checkpoint CHECKPOINT
uv run python scripts/evaluate.py --split test --spread 0.22 --checkpoint CHECKPOINT   # geniş alan
uv run python scripts/correct.py --checkpoint CHECKPOINT     # takılınca devralın
uv run python scripts/train.py --corrections datasets/corrections/lift_spread22.hdf5
uv run python scripts/cell.py --checkpoint CHECKPOINT        # üretim hücresi
```

İlk yöntemi denemek için `train.py` komutuna `--config configs/train_bc.yaml` ekleyin. Üretim hücresinin iş emirleri `configs/cell.yaml` dosyasında; değiştirmek için kod yazmanız gerekmez.

`evaluate.py`, sonuçları `results/metrics/` altına yazar. Buradaki dosyalar benim ölçümlerimdir; aynı adla yeni bir ölçüm yaparsanız üzerine yazılır. Kaydetmek istemiyorsanız `--no-save` ekleyin.

### Benim derslerim ve eğittiğim robotlar

Kayıtlar ve eğitilmiş ağlar depoda değil, deponun [Releases](https://github.com/serhatbozoglu/panda-imitation-learning/releases) sayfasındaki `panda-imitation-learning-data.zip` dosyasında. Proje klasörünün içine açın:

```bash
unzip panda-imitation-learning-data.zip
uv run python scripts/cell.py         # üretim hücresi, benim eğittiğim robotla
```

Paketi **kendi derslerinizi kaydetmeden önce** açın, yoksa aynı adlı dosyaların üzerine yazabilir.

## Klasörler

| Klasör | İçerik |
|---|---|
| `src/panda_imitation_learning/` | Simülasyon, kontrol, kayıt, öğrenme ve görüntüleme kodu |
| `scripts/` | Çalıştırılan komutlar |
| `configs/` | Görev, eğitim ve üretim hücresi ayarları |
| `tests/` | Otomatik testler |
| `results/metrics/` | Yukarıdaki sayıların ham sonuçları |
| `docs/` | Deney notları ve teknik kararlar (İngilizce) |

## Bilmeniz gerekenler

- Robot küpün yerini simülasyondan **tam olarak biliyor**; kamerayla görmüyor.
- Dersleri tek kişi verdi, eğitimler üçer kez tekrarlandı. Küçük farkları kesin sonuç saymayın.
- Öğrenilen tek beceri küp kavramak. Başka şekillerdeki parçaları denemedim.
- MuJoCo sürümü bilerek 3.3'te tutuldu, çünkü robosuite 1.5.1 MuJoCo 4 ile çalışmıyor.

## Kullanılanlar

[robosuite](https://robosuite.ai/), [MuJoCo](https://mujoco.org/) ve [PyTorch](https://pytorch.org/). Hareketleri parça parça tahmin etme fikri [ACT](https://arxiv.org/abs/2304.13705), düzeltmelerden öğrenme fikri [DAgger](https://arxiv.org/abs/1011.0686) çalışmalarıyla akraba; buradaki kod onların uygulaması değil, çok daha basit bir sürüm.

## Lisans

[MIT](LICENSE)
