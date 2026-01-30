import pandas as pd
import numpy as np

# Excel dosyasını oku
input_file = r'c:\Users\user\Desktop\mounthly_modeling_ihsaniye\04- İhasineye AGİ\USBS - İHSANİYE - D02A126.xlsx'
output_file = r'c:\Users\user\Desktop\mounthly_modeling_ihsaniye\04- İhasineye AGİ\Ihsaniye_Akim_Verisi_mm_ay.xlsx'

# Havza alanı (m²)
havza_alani_m2 = 38090790.334201

# Excel'i oku (header=None ile)
df = pd.read_excel(input_file, header=None)

# İlk 2 satır başlık, veri 2. satırdan başlıyor
df = df.iloc[2:].reset_index(drop=True)

# Sütun isimleri
df.columns = ['Ay_No', 'AGI_Adi', 'AGI_No', 'Ay_Adi', 'Yil', 'Min_Debi', 'Maks_Debi', 'Ortalama_Debi_m3sn', 'Toplam_Debi']

# Ay numarası ve yılı sayısal yap
df['Ay_No'] = pd.to_numeric(df['Ay_No'], errors='coerce')
df['Yil'] = pd.to_numeric(df['Yil'], errors='coerce')
df['Ortalama_Debi_m3sn'] = pd.to_numeric(df['Ortalama_Debi_m3sn'], errors='coerce')

# NaN değerleri temizle
df = df.dropna(subset=['Ay_No', 'Yil', 'Ortalama_Debi_m3sn'])

# Her ayın gün sayısı (artık yıl hesabı için fonksiyon)
def gun_sayisi(yil, ay):
    gun_dict = {1: 31, 2: 28, 3: 31, 4: 30, 5: 31, 6: 30, 
                7: 31, 8: 31, 9: 30, 10: 31, 11: 30, 12: 31}
    if ay == 2:
        # Artık yıl kontrolü
        if (yil % 4 == 0 and yil % 100 != 0) or (yil % 400 == 0):
            return 29
    return gun_dict.get(ay, 30)

# m³/sn'den mm/ay'a dönüşüm
# Q (m³/sn) * saniye/ay / havza_alanı (m²) * 1000 (m -> mm)
# saniye/ay = gün_sayısı * 24 * 3600
def debi_to_mm_ay(debi_m3sn, yil, ay, havza_m2):
    gun = gun_sayisi(int(yil), int(ay))
    saniye_ay = gun * 24 * 3600
    hacim_m3 = debi_m3sn * saniye_ay  # Toplam hacim m³
    yukseklik_m = hacim_m3 / havza_m2  # m cinsinden yükseklik
    yukseklik_mm = yukseklik_m * 1000  # mm cinsinden
    return yukseklik_mm

# mm/ay hesapla
df['Akim_mm_ay'] = df.apply(lambda row: debi_to_mm_ay(
    row['Ortalama_Debi_m3sn'], row['Yil'], row['Ay_No'], havza_alani_m2), axis=1)

# Pivot tablo oluştur: Satırlar yıl, sütunlar ay
pivot_df = df.pivot_table(
    index='Yil', 
    columns='Ay_No', 
    values='Akim_mm_ay', 
    aggfunc='first'
)

# Sütun isimlerini ay isimleri yap
ay_isimleri = {1: 'Ocak', 2: 'Şubat', 3: 'Mart', 4: 'Nisan', 5: 'Mayıs', 6: 'Haziran',
               7: 'Temmuz', 8: 'Ağustos', 9: 'Eylül', 10: 'Ekim', 11: 'Kasım', 12: 'Aralık'}

pivot_df.columns = [ay_isimleri.get(int(col), col) for col in pivot_df.columns]

# Sütunları ay sırasına göre düzenle
ay_sirasi = ['Ocak', 'Şubat', 'Mart', 'Nisan', 'Mayıs', 'Haziran', 
             'Temmuz', 'Ağustos', 'Eylül', 'Ekim', 'Kasım', 'Aralık']
pivot_df = pivot_df.reindex(columns=[col for col in ay_sirasi if col in pivot_df.columns])

# Yılları sırala
pivot_df = pivot_df.sort_index()

# Index'i sütun yap
pivot_df = pivot_df.reset_index()
pivot_df.rename(columns={'Yil': 'Yıl'}, inplace=True)

# Excel'e kaydet
with pd.ExcelWriter(output_file, engine='openpyxl') as writer:
    pivot_df.to_excel(writer, sheet_name='Akim_mm_ay', index=False)
    
    # Orijinal m³/sn verilerini de ayrı bir sayfaya ekle
    pivot_m3sn = df.pivot_table(
        index='Yil', 
        columns='Ay_No', 
        values='Ortalama_Debi_m3sn', 
        aggfunc='first'
    )
    pivot_m3sn.columns = [ay_isimleri.get(int(col), col) for col in pivot_m3sn.columns]
    pivot_m3sn = pivot_m3sn.reindex(columns=[col for col in ay_sirasi if col in pivot_m3sn.columns])
    pivot_m3sn = pivot_m3sn.sort_index().reset_index()
    pivot_m3sn.rename(columns={'Yil': 'Yıl'}, inplace=True)
    pivot_m3sn.to_excel(writer, sheet_name='Akim_m3sn', index=False)

print(f"Dosya başarıyla oluşturuldu: {output_file}")
print(f"\nHavza Alanı: {havza_alani_m2:,.2f} m²")
print(f"Veri aralığı: {int(pivot_df['Yıl'].min())} - {int(pivot_df['Yıl'].max())}")
print(f"\nÖrnek çıktı (mm/ay):")
print(pivot_df.head(10).to_string(index=False))
