// Code hote commun aux versions V1 a V4 du mini-projet 2.
#pragma once

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>
#include <cuda_runtime.h>

namespace mp2 {

constexpr int NBS = 256;   // antennes
constexpr int KU = 32;     // utilisateurs

inline void verifier(cudaError_t erreur, const char* operation)
{
    if (erreur != cudaSuccess) {
        std::fprintf(stderr, "%s : %s\n", operation, cudaGetErrorString(erreur));
        std::exit(EXIT_FAILURE);
    }
}

inline void echec(const std::string& message)
{
    std::fprintf(stderr, "%s\n", message.c_str());
    std::exit(EXIT_FAILURE);
}

// Lit un fichier binaire de float ecrit ligne par ligne et verifie sa taille exacte.
inline std::vector<float> lireFloat(const std::string& chemin, size_t nombre)
{
    std::ifstream f(chemin, std::ios::binary | std::ios::ate);
    if (!f) echec("Fichier introuvable : " + chemin);
    const auto octets = static_cast<size_t>(f.tellg());
    if (octets != nombre * sizeof(float)) echec("Taille inattendue : " + chemin);
    std::vector<float> v(nombre);
    f.seekg(0);
    f.read(reinterpret_cast<char*>(v.data()), static_cast<std::streamsize>(octets));
    if (!f) echec("Lecture incomplete : " + chemin);
    return v;
}

inline void ecrireFloat(const std::string& chemin, const std::vector<float>& v)
{
    std::ofstream f(chemin, std::ios::binary);
    if (!f) echec("Ecriture impossible (le dossier existe-t-il ?) : " + chemin);
    f.write(reinterpret_cast<const char*>(v.data()), static_cast<std::streamsize>(v.size() * sizeof(float)));
    if (!f) echec("Ecriture incomplete : " + chemin);
}

struct Identite {
    std::string jeton;
    std::string graine;
};

// Lit MP2_TOKEN et SEED dans 05_Reproducibility/MP2_identity.txt (aucun code permanent).
inline Identite lireIdentite(const std::string& chemin)
{
    std::ifstream f(chemin);
    if (!f) echec("Fichier d'identite introuvable : " + chemin);
    auto valeur = [](const std::string& ligne) {
        const auto p = ligne.find('=');
        if (p == std::string::npos) return std::string();
        const auto debut = ligne.find_first_not_of(" \t", p + 1);
        if (debut == std::string::npos) return std::string();
        const auto fin = ligne.find_last_not_of(" \t\r");
        return ligne.substr(debut, fin - debut + 1);
    };
    Identite id;
    std::string ligne;
    while (std::getline(f, ligne)) {
        if (ligne.rfind("MP2_TOKEN", 0) == 0) id.jeton = valeur(ligne);
        if (ligne.rfind("SEED", 0) == 0) id.graine = valeur(ligne);
    }
    if (id.jeton.empty() || id.graine.empty()) echec("MP2_TOKEN ou SEED vide dans " + chemin);
    return id;
}

} // namespace mp2
