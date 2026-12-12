MALL CUSTOMER INSIGHTS — STRAWBERRY MATCHA

1. Extract folder ini.
2. Simpan Mall_Customers.csv di folder yang sama dengan app.py, atau upload lewat sidebar dashboard.
3. Install Python.
4. Buka terminal di folder ini lalu jalankan:
   pip install -r requirements.txt
5. Jalankan dashboard:
   streamlit run app.py

Kolom CSV yang dibutuhkan:
CustomerID, Gender, Age, Annual Income (k$), Spending Score (1-100)

Halaman dashboard:
- Overview
- Customer Segmentation
- Cluster Profile
- Model Evaluation
- Business Insights

Catatan:
Dashboard menghitung ulang clustering dari data yang diunggah. Nomor cluster dapat berbeda dari notebook karena nomor cluster bersifat label dan dapat tertukar.
Rekomendasi bisnis merupakan interpretasi berdasarkan posisi rata-rata income dan spending score terhadap median dataset.
