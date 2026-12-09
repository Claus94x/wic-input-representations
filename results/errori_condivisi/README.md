# Errori condivisi tra encoder e formati

Tabelle e figure prodotte da `notebooks/WiC_Errori_Condivisi_da_GitHub.ipynb` sulle predizioni out-of-fold dei sette encoder (`results/extra_models/cv/cv_oof_preds.json`). Il notebook gira su Colab con la sola CPU e rigenera tutti questi file leggendo i dati da GitHub a commit fissati (vedi `fonti.json`).

I file sono numerati come le sezioni del notebook. Quelli aggiunti il 9 dicembre 2026 sono:

- `10_kappa_tra_formati.csv`: matrice 6×6 dei κ di Cohen medi tra formati, calcolati a encoder fisso e mediati sui sette encoder;
- `10b_kappa_tra_formati_senza_nomicbert.csv`: la stessa matrice senza NomicBERT;
- `10c_fleiss_per_gruppo.csv`: κ di Fleiss per i sei formati di ogni encoder e per i sette encoder di ogni formato, accanto al κ di Cohen medio dello stesso gruppo;
- `10d_fleiss_riassunto.csv`: medie dei due raggruppamenti, differenza con intervallo bootstrap per lemma e controlli di sensibilità;
- `figura_4_formati_e_fleiss.png`: matrice tra formati e confronto Fleiss/Cohen.

La bozza del paper che usa questi numeri è in `docs/bozze/`, lo scheletro LaTeX per *Intelligenza Artificiale* (Sage) in `docs/papers/intelligenza-artificiale/`.
