# ============================================================================
# PROJET B - SERIES TEMPORELLES : INDICE BOURSIER SIMULE
# Objectif : comparer AR(1), MA(1) et ARMA(1,1) pour prevoir les rendements.
# Les coefficients sont estimes sur 400 observations ; 100 servent au test.
# Lancer depuis le dossier du projet, qui contient figures/ et results/.
# ============================================================================

# 1. PREPARATION ET SIMULATION
# On cree exactement les memes donnees a chaque execution.
set.seed(123)                                        # Fixer le hasard pour retrouver les memes resultats
n <- 500                                             # Nombre total de rendements simules
dir.create("figures", showWarnings = FALSE)          # Creer le dossier des graphiques s'il manque
dir.create("results", showWarnings = FALSE)          # Creer le dossier des tableaux s'il manque
rendement <- arima.sim(model = list(ar = 0.25, ma = -0.35), n = n, sd = 0.012) # Simuler un ARMA(1,1) : a = 0,25 et b = -0,35
indice <- 1000 * exp(cumsum(rendement))              # Construire l'indice a partir des rendements cumules
Indice <- ts(indice, frequency = 1)                  # Mettre l'indice au format serie temporelle
Rendement <- ts(rendement, frequency = 1)            # Mettre les rendements au format serie temporelle

# 2. GRAPHIQUES DES SERIES
# On visualise l'indice et les rendements et on enregistre la figure.
png("figures/plot1_indiceetrendement.png", width = 1400, height = 900, res = 150) # Ouvrir un fichier image
par(mfrow = c(2, 1))                                 # Placer deux graphiques l'un au-dessus de l'autre
plot(Indice, main = "Indice boursier", xlab = "Temps", ylab = "Points d'indice") # Tracer l'indice
plot(Rendement, main = "Rendements simules", xlab = "Temps", ylab = "Rendement logarithmique") # Tracer les rendements
par(mfrow = c(1, 1))                                 # Revenir a un graphique par fenetre
dev.off()                                            # Enregistrer et fermer l'image

# 3. STATISTIQUES DESCRIPTIVES
# On decrit le niveau et la dispersion des deux series.
cat("\n--- Statistiques de l'indice ---\n")              # Afficher le titre de la partie
print(summary(Indice))                              # Afficher min, quartiles, moyenne et max de l'indice
cat("Variance :", var(Indice), "\n")                # Afficher la variance de l'indice
cat("Ecart-type :", sd(Indice), "\n")               # Afficher l'ecart-type de l'indice
cat("\n--- Statistiques des rendements ---\n")        # Afficher le titre de la partie
print(summary(Rendement))                           # Afficher min, quartiles, moyenne et max des rendements
cat("Variance :", var(Rendement), "\n")             # Afficher la variance des rendements
cat("Ecart-type :", sd(Rendement), "\n")            # Afficher l'ecart-type des rendements

# 4. ACF ET PACF
# Ces graphiques aident a reperer les retards qui pourraient etre utiles.
png("figures/ACFetPACF.png", width = 1400, height = 650, res = 150) # Ouvrir le fichier image
par(mfrow = c(1, 2))                                 # Placer les graphiques cote a cote
acf(Rendement, lag.max = 30, main = "ACF des rendements") # Tracer les autocorrelations
pacf(Rendement, lag.max = 30, main = "PACF des rendements") # Tracer les autocorrelations partielles
par(mfrow = c(1, 1))                                 # Revenir a un graphique par fenetre
dev.off()                                            # Enregistrer et fermer l'image

# 5. SEPARATION DES DONNEES
# On estime les modeles sur train et on les evalue plus tard sur test.
train <- window(Rendement, end = 400)                # Garder les observations 1 a 400
test <- window(Rendement, start = 401)               # Garder les observations 401 a 500
reel_test <- as.numeric(test)                        # Transformer les valeurs reelles du test en nombres
cat("\nTrain :", length(train), "observations\n")    # Verifier la taille de l'entrainement
cat("Test  :", length(test), "observations\n")     # Verifier la taille du test

# 6. TESTS DE STATIONNARITE ADF
# H0 : presence d'une racine unitaire. On applique les tests sur train.
if (!requireNamespace("tseries", quietly = TRUE)) stop("Installer tseries avec install.packages('tseries')") # Verifier que le package est installe
adf_rendements <- tseries::adf.test(train)           # Tester les rendements d'entrainement
indice_train <- window(Indice, end = 400)            # Prendre les 400 premiers niveaux de l'indice
adf_indice <- tseries::adf.test(indice_train)        # Tester le niveau de l'indice
print(adf_rendements)                                # Afficher le test sur les rendements
print(adf_indice)                                    # Afficher le test sur l'indice
# NOTE : le message 'p-value smaller than printed p-value' indique p < 0,01.

# 7. ESTIMATION DES TROIS MODELES
# AR(1) : X_t = a X_(t-1) + e_t (avec une moyenne eventuelle).
# MA(1) : X_t = e_t + b e_(t-1) (avec une moyenne eventuelle).
# ARMA(1,1) : X_t = a X_(t-1) + e_t + b e_(t-1) (serie centree).
modele_ar1 <- arima(train, order = c(1, 0, 0), method = "ML") # Estimer le modele AR(1)
modele_ma1 <- arima(train, order = c(0, 0, 1), method = "ML") # Estimer le modele MA(1)
modele_arma11 <- arima(train, order = c(1, 0, 1), method = "ML") # Estimer le modele ARMA(1,1)
print(modele_ar1)                                    # Afficher les coefficients du AR(1)
print(modele_ma1)                                    # Afficher les coefficients du MA(1)
print(modele_arma11)                                 # Afficher les coefficients du ARMA(1,1)

# 8. DIAGNOSTIC DES RESIDUS
# Les residus devraient ne plus montrer d'autocorrelation significative.
residus <- residuals(modele_arma11)                  # Recuperer les residus du modele ARMA(1,1)
png("figures/03_diagnostic_residus_arma.png", width = 1400, height = 650, res = 150) # Ouvrir le fichier image
par(mfrow = c(1, 2))                                 # Afficher les deux diagnostics cote a cote
plot.ts(residus, main = "Residus ARMA(1,1)", ylab = "Residus", xlab = "Temps") # Tracer les residus
acf(residus, lag.max = 30, main = "ACF des residus") # Tracer l'ACF des residus
par(mfrow = c(1, 1))                                 # Revenir a un graphique par fenetre
dev.off()                                            # Enregistrer et fermer l'image
test_ar1 <- Box.test(residuals(modele_ar1), lag = 20, type = "Ljung-Box", fitdf = 1) # Tester les residus AR(1)
test_ma1 <- Box.test(residuals(modele_ma1), lag = 20, type = "Ljung-Box", fitdf = 1) # Tester les residus MA(1)
test_arma11 <- Box.test(residus, lag = 20, type = "Ljung-Box", fitdf = 2) # Tester les residus ARMA(1,1)
comparaison <- data.frame(                             # Creer le tableau AIC et Ljung-Box
  Modele = c("AR(1)", "MA(1)", "ARMA(1,1)"),          # Donner les noms des trois modeles
  AIC = c(AIC(modele_ar1), AIC(modele_ma1), AIC(modele_arma11)), # Ajouter les AIC
  P_value_Ljung_Box = c(test_ar1$p.value, test_ma1$p.value, test_arma11$p.value) # Ajouter les p-values
)                                                   # Terminer le tableau
print(comparaison)                                   # Afficher le tableau de diagnostic

# 9. PREMIERE PREVISION (OBSERVATION 401)
# On verifie que chaque modele sait prevoir le premier rendement du test.
p_ar1 <- as.numeric(predict(modele_ar1, n.ahead = 1)$pred) # Prevoir X_401 avec AR(1)
p_ma1 <- as.numeric(predict(modele_ma1, n.ahead = 1)$pred) # Prevoir X_401 avec MA(1)
p_arma11 <- as.numeric(predict(modele_arma11, n.ahead = 1)$pred) # Prevoir X_401 avec ARMA(1,1)
reel <- as.numeric(test[1])                          # Recuperer le vrai rendement X_401
comparaison_prev <- data.frame(                      # Creer un tableau des premieres previsions
  Modele = c("AR(1)", "MA(1)", "ARMA(1,1)"),          # Donner les noms des modeles
  Prevision = c(p_ar1, p_ma1, p_arma11),             # Mettre les trois previsions
  Reel = rep(reel, 3)                               # Repeter la valeur reelle trois fois
)                                                   # Terminer le tableau
comparaison_prev$Erreur_absolue <- abs(comparaison_prev$Reel - comparaison_prev$Prevision) # Calculer les erreurs absolues
print(comparaison_prev)                              # Afficher les premieres erreurs

# 10. PREVISIONS GLISSANTES AR(1)
# On prevoit le jour suivant avec le rendement du jour precedent.
a_ar <- as.numeric(modele_ar1$coef["ar1"])         # Recuperer le coefficient a du AR(1)
moyenne_ar <- as.numeric(modele_ar1$coef["intercept"]) # Recuperer la moyenne estimee
r <- as.numeric(Rendement)                           # Recuperer tous les rendements sous forme numerique
prev_gliss_ar1 <- numeric(length(test))              # Preparer 100 cases pour les previsions
for (i in seq_along(reel_test)) {                    # Parcourir les 100 jours du test
  t <- length(train) + i                            # Calculer le numero du jour a prevoir
  prev_gliss_ar1[i] <- moyenne_ar + a_ar * (r[t - 1] - moyenne_ar) # Prevoir avec le rendement connu precedent
}                                                   # Terminer la boucle AR(1)

# 11. PREVISIONS GLISSANTES MA(1)
# On utilise le dernier choc estime ; on actualise le choc apres chaque observation.
b_ma <- as.numeric(modele_ma1$coef["ma1"])          # Recuperer le coefficient b du MA(1)
moyenne_ma <- as.numeric(modele_ma1$coef["intercept"]) # Recuperer la moyenne estimee
dernier_choc <- as.numeric(tail(residuals(modele_ma1), 1)) # Recuperer le dernier choc estime sur train
prev_gliss_ma1 <- numeric(length(test))              # Preparer 100 cases pour les previsions
for (i in seq_along(reel_test)) {                    # Parcourir les 100 jours du test
  prev_gliss_ma1[i] <- moyenne_ma + b_ma * dernier_choc # Prevoir avec le choc precedent
  dernier_choc <- reel_test[i] - prev_gliss_ma1[i]   # Actualiser le choc apres avoir observe le vrai rendement
}                                                   # Terminer la boucle MA(1)

# 12. PREVISIONS GLISSANTES ARMA(1,1)
# On utilise le dernier rendement et le dernier choc ; a et b restent fixes.
a <- as.numeric(modele_arma11$coef["ar1"])          # Recuperer le coefficient a du ARMA(1,1)
b <- as.numeric(modele_arma11$coef["ma1"])          # Recuperer le coefficient b du ARMA(1,1)
moyenne <- as.numeric(modele_arma11$coef["intercept"]) # Recuperer la moyenne estimee
dernier_choc_arma <- as.numeric(tail(residuals(modele_arma11), 1)) # Recuperer le dernier choc du train
dernier_rendement <- as.numeric(tail(train, 1))      # Recuperer le dernier rendement du train
prev_gliss_arma11 <- numeric(length(test))           # Preparer 100 cases pour les previsions
for (i in seq_along(reel_test)) {                    # Parcourir les 100 jours du test
  prev_gliss_arma11[i] <- moyenne + a * (dernier_rendement - moyenne) + b * dernier_choc_arma # Prevoir X_t avec a et b
  dernier_choc_arma <- reel_test[i] - prev_gliss_arma11[i] # Actualiser le choc apres la prevision
  dernier_rendement <- reel_test[i]                  # Actualiser le dernier rendement observe
}                                                   # Terminer la boucle ARMA(1,1)
cat("\nVerification MA(1) :", prev_gliss_ma1[1], "et", p_ma1, "\n") # Comparer deux calculs de X_401
cat("Verification ARMA :", prev_gliss_arma11[1], "et", p_arma11, "\n") # Comparer deux calculs de X_401

# 13. BASELINE ET ERREURS DE PREVISION
# La baseline prevoit toujours zero. MAE et RMSE doivent etre les plus petites possible.
prev_zero <- rep(0, length(test))                    # Creer 100 previsions egales a zero
erreurs_zero <- reel_test - prev_zero                 # Calculer les erreurs de la baseline
erreurs_ar1 <- reel_test - prev_gliss_ar1            # Calculer les erreurs AR(1)
erreurs_ma1 <- reel_test - prev_gliss_ma1            # Calculer les erreurs MA(1)
erreurs_arma11 <- reel_test - prev_gliss_arma11      # Calculer les erreurs ARMA(1,1)
mae_zero <- mean(abs(erreurs_zero))                  # Calculer la MAE de la baseline
mae_ar1 <- mean(abs(erreurs_ar1))                    # Calculer la MAE du AR(1)
mae_ma1 <- mean(abs(erreurs_ma1))                    # Calculer la MAE du MA(1)
mae_arma11 <- mean(abs(erreurs_arma11))              # Calculer la MAE du ARMA(1,1)
rmse_zero <- sqrt(mean(erreurs_zero^2))             # Calculer la RMSE de la baseline
rmse_ar1 <- sqrt(mean(erreurs_ar1^2))               # Calculer la RMSE du AR(1)
rmse_ma1 <- sqrt(mean(erreurs_ma1^2))               # Calculer la RMSE du MA(1)
rmse_arma11 <- sqrt(mean(erreurs_arma11^2))         # Calculer la RMSE du ARMA(1,1)

# 14. GRAPHIQUE DES PREVISIONS
# On compare les rendements reels aux rendements prevus par ARMA(1,1).
jours_test <- (length(train) + 1):n                  # Numeros des observations 401 a 500
png("figures/04_previsions_arma.png", width = 1400, height = 750, res = 150) # Ouvrir le fichier image
plot(jours_test, reel_test * 100, type = "l", col = "black", lwd = 1.5, xlab = "Observation", ylab = "Rendement logarithmique (%)", main = "Rendements reels et previsions ARMA(1,1)") # Tracer les rendements reels
lines(jours_test, prev_gliss_arma11 * 100, col = "blue", lwd = 1.5) # Ajouter les previsions ARMA
abline(h = 0, lty = 2, col = "gray")                # Tracer la ligne de rendement nul
legend("topright", legend = c("Rendements reels", "Previsions ARMA(1,1)"), col = c("black", "blue"), lty = 1, lwd = 1.5, bty = "n") # Ajouter la legende
dev.off()                                            # Enregistrer et fermer l'image

# 15. INTERVALLES DE PREVISION A 95 %
# On donne une fourchette autour des previsions, puis on calcule sa couverture.
prev_401 <- predict(modele_arma11, n.ahead = 1)     # Prevoir le premier jour et son incertitude
valeur_prevue <- as.numeric(prev_401$pred)          # Recuperer la prevision du jour 401
s <- as.numeric(prev_401$se)                        # Recuperer l'erreur standard a un pas
borne_inf <- valeur_prevue - 1.96 * s               # Calculer la borne basse du jour 401
borne_sup <- valeur_prevue + 1.96 * s               # Calculer la borne haute du jour 401
borne_inf_100 <- prev_gliss_arma11 - 1.96 * s       # Calculer les 100 bornes basses
borne_sup_100 <- prev_gliss_arma11 + 1.96 * s       # Calculer les 100 bornes hautes
couvert <- reel_test >= borne_inf_100 & reel_test <= borne_sup_100 # Verifier si chaque rendement est dans son intervalle
taux_couverture <- mean(couvert) * 100              # Calculer le pourcentage de rendements couverts
cat("\nCouverture :", sum(couvert), "/", length(test), "soit", taux_couverture, "%\n") # Afficher la couverture
cat("Intervalle jour 401 :", borne_inf * 100, "a", borne_sup * 100, "%\n") # Afficher l'intervalle de depart

# 16. GRAPHIQUE AVEC LES INTERVALLES
# On dessine les deux bornes a 95 % autour des 100 previsions glissantes.
png("figures/05_previsions_intervalles.png", width = 1400, height = 750, res = 150) # Ouvrir le fichier image
plot(jours_test, reel_test * 100, type = "l", col = "black", lwd = 1.5, ylim = range(c(reel_test, borne_inf_100, borne_sup_100)) * 100, xlab = "Observation", ylab = "Rendement logarithmique (%)", main = "Previsions ARMA(1,1) et intervalles a 95 %") # Tracer les rendements reels
lines(jours_test, borne_inf_100 * 100, col = "red", lty = 2) # Tracer la borne basse
lines(jours_test, borne_sup_100 * 100, col = "red", lty = 2) # Tracer la borne haute
lines(jours_test, prev_gliss_arma11 * 100, col = "blue", lwd = 1.5) # Tracer la prevision centrale
abline(h = 0, lty = 3, col = "gray")                # Tracer la ligne de rendement nul
legend("top", inset = c(0, -0.02), legend = c("Rendements reels", "Previsions ARMA(1,1)", "Intervalles a 95 %"), col = c("black", "blue", "red"), lty = c(1, 1, 2), lwd = c(1.5, 1.5, 1), horiz = TRUE, bty = "n", cex = 0.8) # Ajouter la legende en haut
dev.off()                                            # Enregistrer et fermer l'image

# 17. TABLEAU FINAL DES PERFORMANCES
# On regroupe l'ajustement, les erreurs de prevision et les tests de residus.
tableau_final <- data.frame(                        # Creer le tableau recapitulatif
  Modele = c("Baseline", "AR(1)", "MA(1)", "ARMA(1,1)"), # Donner les noms des methodes
  AIC = c(NA, AIC(modele_ar1), AIC(modele_ma1), AIC(modele_arma11)), # Ajouter les AIC
  MAE = c(mae_zero, mae_ar1, mae_ma1, mae_arma11) * 100, # Ajouter les MAE en pourcentage
  RMSE = c(rmse_zero, rmse_ar1, rmse_ma1, rmse_arma11) * 100, # Ajouter les RMSE en pourcentage
  Ljung_Box = c(NA, test_ar1$p.value, test_ma1$p.value, test_arma11$p.value) # Ajouter les p-values des residus
)                                                   # Terminer le tableau
print(tableau_final)                                # Afficher les resultats complets
write.csv(tableau_final, "results/comparaison_modeles.csv", row.names = FALSE) # Enregistrer le tableau CSV

# 18. RECHERCHE D'AUTRES ORDRES (p, q)
# On compare les ARMA avec p et q compris entre 0 et 3, sur train seulement.
recherche_modeles <- data.frame(p = integer(), q = integer(), AIC = numeric(), BIC = numeric()) # Creer un tableau vide
for (p in 0:3) {                                    # Tester p de 0 a 3
  for (q in 0:3) {                                  # Tester q de 0 a 3
    modele <- try(arima(train, order = c(p, 0, q), method = "ML"), silent = TRUE) # Estimer ARMA(p,q) en evitant un arret si erreur
    if (!inherits(modele, "try-error")) {           # Conserver uniquement les modeles estimes
      recherche_modeles <- rbind(recherche_modeles, data.frame(p = p, q = q, AIC = AIC(modele), BIC = BIC(modele))) # Ajouter ses scores
    }                                               # Fin de la verification du modele
  }                                                 # Fin de la boucle q
}                                                   # Fin de la boucle p
recherche_modeles <- recherche_modeles[order(recherche_modeles$AIC), ] # Classer par AIC croissant
print(recherche_modeles)                            # Afficher les 16 modeles testes
write.csv(recherche_modeles, "results/recherche_modeles.csv", row.names = FALSE) # Enregistrer la recherche

# 19. INTERVALLES DE CONFIANCE DES COEFFICIENTS
# Ils concernent les coefficients a et b, pas la valeur future de X_t.
coef_arma <- modele_arma11$coef                      # Recuperer les coefficients du ARMA(1,1)
se_arma <- sqrt(diag(modele_arma11$var.coef))        # Recuperer leurs erreurs standards
borne_inf_coef <- coef_arma - 1.96 * se_arma         # Calculer leurs bornes basses approximatives
borne_sup_coef <- coef_arma + 1.96 * se_arma         # Calculer leurs bornes hautes approximatives
intervalles_coef <- data.frame(                      # Creer le tableau des intervalles des coefficients
  Coefficient = names(coef_arma),                   # Nommer chaque coefficient
  Estimation = as.numeric(coef_arma),               # Ajouter la valeur estimee
  Borne_inf = as.numeric(borne_inf_coef),           # Ajouter sa borne inferieure
  Borne_sup = as.numeric(borne_sup_coef)            # Ajouter sa borne superieure
)                                                   # Terminer le tableau
print(intervalles_coef)                             # Afficher les intervalles
write.csv(intervalles_coef, "results/intervalles_coefficients.csv", row.names = FALSE) # Enregistrer les intervalles

# 20. VERIFICATIONS FINALES
# On s'assure que les premiers jours sont coherents et on liste les fichiers.
stopifnot(isTRUE(all.equal(prev_gliss_ar1[1], p_ar1, tolerance = 1e-8))) # Verifier la premiere prevision AR(1)
stopifnot(isTRUE(all.equal(prev_gliss_ma1[1], p_ma1, tolerance = 1e-8))) # Verifier la premiere prevision MA(1)
stopifnot(isTRUE(all.equal(prev_gliss_arma11[1], p_arma11, tolerance = 1e-8))) # Verifier la premiere prevision ARMA(1,1)
cat("\nFigures creees :\n")                         # Afficher le titre des figures
print(list.files("figures"))                        # Lister les graphiques disponibles
cat("\nTableaux crees :\n")                          # Afficher le titre des tableaux
print(list.files("results"))                        # Lister les tableaux disponibles
cat("\nFin du projet B : script execute.\n")       # Afficher un message de fin
