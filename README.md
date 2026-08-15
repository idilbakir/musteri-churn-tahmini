# Müşteri Ayrılma (Churn) Tahmini

Türkiye Yapay Zeka Akademisi – Makine Öğrenmesi Ara Ödev

## Projenin Amacı

Müşterilerin abonelikten ayrılıp ayrılmayacağını (churn) tahmin eden basit bir sınıflandırma
akışı kurmak. Amaç karmaşık bir model kurmak değil, derste işlenen temel adımları uçtan uca
uygulamak: veri hazırlama, eksik değer doldurma, encoding, öznitelik üretme,
train-validation-test bölme, model eğitimi ve metriklerle değerlendirme.

## Veri Seti

Elimde hazır bir müşteri veri seti olmadığı için 400 satırlık örnek bir veri seti Python
içinde üretiliyor. `numpy` seed'i sabit olduğu için kod her çalıştırıldığında aynı sonucu
verir, ayrı bir CSV dosyasına ihtiyaç yoktur.

Sütunlar:

| Sütun | Açıklama |
|---|---|
| `yas` | Müşteri yaşı |
| `gelir` | Aylık gelir (TL) |
| `abonelik_suresi` | Kaç aydır abone olduğu |
| `destek_talebi_sayisi` | Açtığı destek talebi sayısı |
| `sehir` | Şehir (İstanbul, Ankara, İzmir, Bursa) |
| `uyelik_tipi` | Standart / Plus / Premium |
| `churn` | Hedef değişken (0 = kalır, 1 = ayrılır) |

Churn değeri rastgele değil; destek talebi arttıkça, abonelik süresi ve gelir azaldıkça
ayrılma olasılığı artacak şekilde üretildi. Böylece modellerin öğrenebileceği gerçek bir
ilişki oluştu. Ayrıca gerçek veriye benzemesi için `gelir` ve `sehir` sütunlarına bilerek
birkaç eksik değer eklendi.

## Kurulum ve Çalıştırma

```bash
pip install -r requirements.txt
python churn_tahmini.py
```

## Yapılan Adımlar

1. Veri setinin oluşturulması
2. İlk satırlar, boyut ve hedef değişken dağılımının incelenmesi
3. Eksik değer kontrolü (`gelir` medyan, `sehir` mod ile dolduruldu)
4. Yeni öznitelikler: `destek_talebi_var_mi`, `abonelik_yili`, `gelir_grubu`
5. Kategorik değişkenlerin One-Hot Encoding ile sayısala çevrilmesi
6. %60 train / %20 validation / %20 test bölme (`stratify` ile)
7. `StandardScaler` ile ölçekleme (scaler sadece train ile fit edildi)
8. Logistic Regression, KNN ve Decision Tree modellerinin eğitilmesi
9. Validation sonuçlarına göre model seçimi ve test setinde değerlendirme

## Sonuçlar

Validation sonuçları:

| Model | Accuracy | F1 |
|---|---|---|
| Logistic Regression | 0.750 | 0.677 |
| KNN | 0.750 | 0.667 |
| Decision Tree | 0.700 | 0.586 |

Seçilen model **Logistic Regression** (F1 skoruna göre). Test sonuçları:

| Metrik | Değer |
|---|---|
| Accuracy | 0.812 |
| Precision | 0.781 |
| Recall | 0.758 |
| F1-score | 0.769 |

Confusion matrix:

```
[[40  7]
 [ 8 25]]
```

## Kısa Yorum

Üç model arasında en iyi sonucu Logistic Regression verdi. Bunun sebebi veriyi üretirken
kullandığım ilişkinin büyük ölçüde doğrusal olması; Logistic Regression bu tip veriye çok
uygun bir model. KNN accuracy'de aynı seviyede kaldı ama F1 skoru biraz daha düşük çıktı;
mesafe tabanlı çalıştığı için One-Hot Encoding sonrası artan sütun sayısından daha çok
etkileniyor. Decision Tree ise `max_depth=4` ile sınırlandırıldığı için veriyi daha kaba
bölüyor ve en düşük skoru veriyor.

Test setinde accuracy %81, F1 %77 çıktı. Confusion matrix'e bakıldığında model iki sınıfı da
benzer başarıda ayırıyor. Churn probleminde ayrılacak müşteriyi kaçırmak, yanlış alarm
vermekten daha maliyetli olduğu için pratikte recall değerini ayrıca takip etmek gerekir;
gerekirse karar eşiği 0.5'ten aşağı çekilerek recall artırılabilir.
