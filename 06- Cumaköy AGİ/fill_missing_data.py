import pandas as pd
import numpy as np

# Excel dosyasını oku
input_file = r'c:\Users\user\Desktop\mounthly_modeling_ihsaniye\04- İhasineye AGİ\USBS - İHSANİYE - D02A126.xlsx'
output_file = r'c:\Users\user\Desktop\mounthly_modeling_ihsaniye\04- İhasineye AGİ\Ihsaniye_Akim_Tamamlanmis_mm_ay.xlsx'

# Havza alanı (m²)
havza_alani_m2 = 38090790.334201

# Excel'i oku
df = pd.read_excel(input_file, header=None)
df = df.iloc[2:].reset_index(drop=True)
df.columns = ['Ay_No', 'AGI_Adi', 'AGI_No', 'Ay_Adi', 'Yil', 'Min_Debi', 'Maks_Debi', 'Ortalama_Debi_m3sn', 'Toplam_Debi']

df['Ay_No'] = pd.to_numeric(df['Ay_No'], errors='coerce')
df['Yil'] = pd.to_numeric(df['Yil'], errors='coerce')
df['Ortalama_Debi_m3sn'] = pd.to_numeric(df['Ortalama_Debi_m3sn'], errors='coerce')
df = df.dropna(subset=['Ay_No', 'Yil', 'Ortalama_Debi_m3sn'])

# Gün sayısı fonksiyonu
def gun_sayisi(yil, ay):
    gun_dict = {1: 31, 2: 28, 3: 31, 4: 30, 5: 31, 6: 30, 
                7: 31, 8: 31, 9: 30, 10: 31, 11: 30, 12: 31}
    if ay == 2:
        if (yil % 4 == 0 and yil % 100 != 0) or (yil % 400 == 0):
            return 29
    return gun_dict.get(ay, 30)

# m³/sn'den mm/ay'a dönüşüm
def debi_to_mm_ay(debi_m3sn, yil, ay, havza_m2):
    gun = gun_sayisi(int(yil), int(ay))
    saniye_ay = gun * 24 * 3600
    hacim_m3 = debi_m3sn * saniye_ay
    yukseklik_m = hacim_m3 / havza_m2
    yukseklik_mm = yukseklik_m * 1000
    return yukseklik_mm

# mm/ay hesapla
df['Akim_mm_ay'] = df.apply(lambda row: debi_to_mm_ay(
    row['Ortalama_Debi_m3sn'], row['Yil'], row['Ay_No'], havza_alani_m2), axis=1)

# Pivot tablo oluştur
pivot_df = df.pivot_table(index='Yil', columns='Ay_No', values='Akim_mm_ay', aggfunc='first')

# 2004-2017 aralığı için tam bir DataFrame oluştur
years = list(range(2004, 2018))
months = list(range(1, 13))
full_index = pd.Index(years, name='Yil')
full_columns = pd.Index(months, name='Ay_No')

# Mevcut veriyi yeni DataFrame'e aktar
pivot_full = pd.DataFrame(index=full_index, columns=full_columns, dtype=float)
for year in years:
    for month in months:
        if year in pivot_df.index and month in pivot_df.columns:
            pivot_full.loc[year, month] = pivot_df.loc[year, month]

print("="*70)
print("EKSİK VERİ TAMAMLAMA RAPORU")
print("="*70)

# Eksik verileri tespit et
eksik_veriler = []
for year in years:
    for month in months:
        if pd.isna(pivot_full.loc[year, month]):
            eksik_veriler.append((year, month))

print(f"\nToplam eksik veri: {len(eksik_veriler)} ay")
print("\nEksik veriler:")
for year, month in eksik_veriler:
    print(f"  - {year} / Ay {month}")

# Her ay için ortalama hesapla (mevcut verilerden)
aylik_ortalamalar = {}
for month in months:
    values = pivot_full[month].dropna()
    if len(values) > 0:
        aylik_ortalamalar[month] = values.mean()
    else:
        aylik_ortalamalar[month] = np.nan

print("\n" + "-"*70)
print("AYLIK ORTALAMALAR (mevcut verilerden):")
print("-"*70)
ay_isimleri = {1: 'Ocak', 2: 'Şubat', 3: 'Mart', 4: 'Nisan', 5: 'Mayıs', 6: 'Haziran',
               7: 'Temmuz', 8: 'Ağustos', 9: 'Eylül', 10: 'Ekim', 11: 'Kasım', 12: 'Aralık'}
for month, avg in aylik_ortalamalar.items():
    print(f"  {ay_isimleri[month]:10s}: {avg:.2f} mm/ay")

# Eksik veri doldurma
pivot_filled = pivot_full.copy()
doldurulan_veriler = []

# Tek eksik ayları tespit et (lineer interpolasyon için)
# Bir ay eksikse ve önceki ve sonraki ay mevcutsa -> lineer interpolasyon
for year in years:
    for month in months:
        if pd.isna(pivot_filled.loc[year, month]):
            # Önceki ve sonraki ayı kontrol et
            prev_month = month - 1
            next_month = month + 1
            prev_year = year
            next_year = year
            
            # Yıl geçişlerini kontrol et
            if prev_month == 0:
                prev_month = 12
                prev_year = year - 1
            if next_month == 13:
                next_month = 1
                next_year = year + 1
            
            # Önceki ve sonraki değerleri al
            prev_val = None
            next_val = None
            
            if prev_year >= 2004 and prev_year <= 2017:
                prev_val = pivot_filled.loc[prev_year, prev_month] if not pd.isna(pivot_filled.loc[prev_year, prev_month]) else None
            if next_year >= 2004 and next_year <= 2017:
                next_val = pivot_filled.loc[next_year, next_month] if not pd.isna(pivot_filled.loc[next_year, next_month]) else None
            
            # Tek eksik ay: lineer interpolasyon
            if prev_val is not None and next_val is not None:
                interpolated = (prev_val + next_val) / 2
                pivot_filled.loc[year, month] = interpolated
                doldurulan_veriler.append((year, month, 'Lineer İnterpolasyon', interpolated))

# Kalan eksikleri aylık ortalama ile doldur
for year in years:
    for month in months:
        if pd.isna(pivot_filled.loc[year, month]):
            avg_val = aylik_ortalamalar[month]
            pivot_filled.loc[year, month] = avg_val
            doldurulan_veriler.append((year, month, 'Aylık Ortalama', avg_val))

print("\n" + "-"*70)
print("DOLDURULAN VERİLER:")
print("-"*70)
for year, month, method, value in doldurulan_veriler:
    print(f"  {year} {ay_isimleri[month]:10s}: {value:8.2f} mm/ay  ({method})")

# Sütun isimlerini ay isimleri yap
pivot_filled.columns = [ay_isimleri[col] for col in pivot_filled.columns]

# Sütunları ay sırasına göre düzenle
ay_sirasi = ['Ocak', 'Şubat', 'Mart', 'Nisan', 'Mayıs', 'Haziran', 
             'Temmuz', 'Ağustos', 'Eylül', 'Ekim', 'Kasım', 'Aralık']
pivot_filled = pivot_filled[ay_sirasi]

# Index'i sütun yap
pivot_filled = pivot_filled.reset_index()
pivot_filled.rename(columns={'Yil': 'Yıl'}, inplace=True)

# Excel'e kaydet
with pd.ExcelWriter(output_file, engine='openpyxl') as writer:
    # Tamamlanmış veri
    pivot_filled.to_excel(writer, sheet_name='Tamamlanmis_mm_ay', index=False)
    
    # Orijinal veri (eksiklerle birlikte)
    pivot_original = pivot_full.copy()
    pivot_original.columns = [ay_isimleri[col] for col in pivot_original.columns]
    pivot_original = pivot_original[ay_sirasi].reset_index()
    pivot_original.rename(columns={'Yil': 'Yıl'}, inplace=True)
    pivot_original.to_excel(writer, sheet_name='Orijinal_mm_ay', index=False)
    
    # Doldurma bilgisi
    info_df = pd.DataFrame(doldurulan_veriler, columns=['Yıl', 'Ay_No', 'Yöntem', 'Değer (mm/ay)'])
    info_df['Ay'] = info_df['Ay_No'].map(ay_isimleri)
    info_df = info_df[['Yıl', 'Ay', 'Yöntem', 'Değer (mm/ay)']]
    info_df.to_excel(writer, sheet_name='Doldurma_Bilgisi', index=False)

print("\n" + "="*70)
print(f"Dosya başarıyla oluşturuldu: {output_file}")
print("="*70)
print("\nSayfalar:")
print("  1. Tamamlanmis_mm_ay - Eksikler doldurulmuş veri")
print("  2. Orijinal_mm_ay - Orijinal veri (eksiklerle)")
print("  3. Doldurma_Bilgisi - Hangi değerin nasıl doldurulduğu")
print("\n" + "="*70)
print("TAMAMLANMIŞ VERİ (2004-2017):")
print("="*70)
print(pivot_filled.to_string(index=False))
