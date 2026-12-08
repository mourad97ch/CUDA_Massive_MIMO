// Programme hote V4 : un lot de B canaux (H_lot.bin) traite avec 1, 2 puis 4 flux CUDA. Algorithme de V3, inchange.
// Usage : mp2_v4.exe <dossier_reference> <dossier_sorties> <fichier_identite> <dossier_csv> [repetitions]
// Ecrit <sorties>/streams_S/Ainv2_lot.bin et <dossier_csv>/v4_Sstream.csv (S = 1, 2, 4) puis v4_throughput_summary.csv.
#include <algorithm>
#include <cstdint>
#include <functional>
#include <string>
#include <vector>

#include "../../common/mp2_common.h"
#include "v4_kernels.h"

using mp2::KU;
using mp2::NBS;
using mp2::verifier;

namespace {

constexpr size_t TAILLE_H = static_cast<size_t>(NBS) * KU;   // elements de H (un canal)
constexpr size_t TAILLE_A = static_cast<size_t>(KU) * KU;    // elements de A et de Ainv2 (un canal)

// Tampons du GPU d'un canal : chaque canal a les siens, donc deux canaux n'ecrivent jamais au meme endroit.
struct CanalGPU {
    float *H = nullptr, *Ht = nullptr, *A = nullptr, *Ainv2 = nullptr;
};

float* allouer(size_t elements, const char* nom)
{
    float* p = nullptr;
    verifier(cudaMalloc(&p, elements * sizeof(float)), nom);
    return p;
}

float* allouerHoteEpingle(size_t elements, const char* nom)
{
    float* p = nullptr;
    verifier(cudaMallocHost(&p, elements * sizeof(float)), nom);
    return p;
}

// Un canal : copie de H, chaine de V3 (transposee, produit, noyau fusionne), copie du resultat.
// Tout est mis en file sur le meme flux : l'ordre des quatre etapes est donc garanti pour ce canal.
void traiterCanal(const float* hoteH, float* hoteSortie, const CanalGPU& c, cudaStream_t flux)
{
    verifier(cudaMemcpyAsync(c.H, hoteH, TAILLE_H * sizeof(float), cudaMemcpyHostToDevice, flux), "Copie H2D");
    lancerTransposee(c.H, c.Ht, NBS, KU, flux);
    lancerProduit(c.Ht, c.H, c.A, KU, NBS, KU, flux);
    lancerAinv2Fusionne(c.A, c.Ainv2, KU, flux);
    verifier(cudaMemcpyAsync(hoteSortie, c.Ainv2, TAILLE_A * sizeof(float), cudaMemcpyDeviceToHost, flux), "Copie D2H");
}

struct Resultat {
    int flux;
    double moyenne_ms;
    double min_ms;
    std::vector<float> sortie;
};

// Traite le lot complet avec 'nbFlux' flux : le canal r va sur le flux r % nbFlux.
Resultat mesurerLot(int nbFlux, int B, int repetitions, const float* hoteH, float* hoteSortie, const std::vector<CanalGPU>& canaux)
{
    std::vector<cudaStream_t> flux(nbFlux);
    for (auto& f : flux) verifier(cudaStreamCreate(&f), "Creation flux");   // flux bloquants : synchronises avec le flux 0

    auto lot = [&] {
        for (int r = 0; r < B; ++r) traiterCanal(hoteH + r * TAILLE_H, hoteSortie + r * TAILLE_A, canaux[r], flux[r % nbFlux]);
    };

    lot();   // echauffement : un lot complet
    verifier(cudaGetLastError(), "Lancement du lot");
    verifier(cudaDeviceSynchronize(), "Execution du lot");

    cudaEvent_t debut, fin;
    verifier(cudaEventCreate(&debut), "Creation evenement");
    verifier(cudaEventCreate(&fin), "Creation evenement");
    double somme = 0.0, minimum = 1.0e30;
    for (int rep = 0; rep < repetitions; ++rep) {
        // Les evenements sont sur le flux 0 : il attend la fin de tous les flux bloquants avant 'fin'
        // et fait attendre 'debut' a tous les flux qui suivent. Ils encadrent donc le lot complet.
        verifier(cudaEventRecord(debut, 0), "Debut mesure");
        lot();
        verifier(cudaEventRecord(fin, 0), "Fin mesure");
        verifier(cudaGetLastError(), "Lancements mesures");
        verifier(cudaEventSynchronize(fin), "Attente fin mesure");
        float ms = 0.0f;
        verifier(cudaEventElapsedTime(&ms, debut, fin), "Lecture duree");
        somme += ms;
        minimum = std::min(minimum, static_cast<double>(ms));
    }
    verifier(cudaEventDestroy(debut), "Liberation evenement");
    verifier(cudaEventDestroy(fin), "Liberation evenement");
    for (auto f : flux) verifier(cudaStreamDestroy(f), "Liberation flux");

    Resultat res{nbFlux, somme / repetitions, minimum, std::vector<float>(hoteSortie, hoteSortie + B * TAILLE_A)};
    return res;
}

} // namespace

int main(int argc, char* argv[])
{
    if (argc < 5 || argc > 6) {
        std::fprintf(stderr, "Utilisation : mp2_v4.exe <reference> <sorties> <identite> <dossier_csv> [repetitions]\n");
        return EXIT_FAILURE;
    }
    const std::string reference = argv[1], sorties = argv[2], dossierCsv = argv[4];
    const int repetitions = (argc == 6) ? std::atoi(argv[5]) : 100;
    if (repetitions < 1) mp2::echec("Nombre de repetitions invalide.");

    const mp2::Identite id = mp2::lireIdentite(argv[3]);
    std::printf("MP2_TOKEN=%s,SEED=%s\n", id.jeton.c_str(), id.graine.c_str());

    cudaDeviceProp gpu{};
    verifier(cudaGetDeviceProperties(&gpu, 0), "Proprietes du GPU");
    std::printf("GPU=%s,CC=%d.%d,SM=%d\n", gpu.name, gpu.major, gpu.minor, gpu.multiProcessorCount);

    // Le nombre de canaux B se deduit de la taille de H_lot.bin (un canal = 256 x 32 float).
    std::ifstream taille(reference + "/H_lot.bin", std::ios::binary | std::ios::ate);
    if (!taille) mp2::echec("Fichier introuvable : " + reference + "/H_lot.bin");
    const size_t octets = static_cast<size_t>(taille.tellg());
    if (octets == 0 || octets % (TAILLE_H * sizeof(float)) != 0) mp2::echec("Taille inattendue : H_lot.bin");
    const int B = static_cast<int>(octets / (TAILLE_H * sizeof(float)));
    std::printf("Lot : B=%d canaux, repetitions=%d\n", B, repetitions);

    const std::vector<float> lotH = mp2::lireFloat(reference + "/H_lot.bin", B * TAILLE_H);
    // Memoire hote epinglee : necessaire pour que les copies asynchrones puissent se recouvrir avec les noyaux.
    float* hoteH = allouerHoteEpingle(B * TAILLE_H, "Allocation hote H");
    float* hoteSortie = allouerHoteEpingle(B * TAILLE_A, "Allocation hote Ainv2");
    std::copy(lotH.begin(), lotH.end(), hoteH);

    std::vector<CanalGPU> canaux(B);
    for (auto& c : canaux) {
        c.H = allouer(TAILLE_H, "Allocation H");
        c.Ht = allouer(TAILLE_H, "Allocation Ht");
        c.A = allouer(TAILLE_A, "Allocation A");
        c.Ainv2 = allouer(TAILLE_A, "Allocation Ainv2");
    }

    std::vector<Resultat> resultats;
    for (int nbFlux : {1, 2, 4}) resultats.push_back(mesurerLot(nbFlux, B, repetitions, hoteH, hoteSortie, canaux));

    // Controle : les trois configurations doivent donner exactement le meme resultat (meme algorithme, memes operations).
    for (const auto& r : resultats) {
        const bool identique = std::memcmp(r.sortie.data(), resultats[0].sortie.data(), r.sortie.size() * sizeof(float)) == 0;
        std::printf("Flux=%d : sortie %s a celle de 1 flux\n", r.flux, identique ? "identique" : "DIFFERENTE");
        mp2::ecrireFloat(sorties + "/streams_" + std::to_string(r.flux) + "/Ainv2_lot.bin", r.sortie);
    }

    for (const auto& r : resultats) {
        const double debit = 1000.0 * B / r.moyenne_ms;   // canaux par seconde
        const std::string nom = dossierCsv + "/v4_" + std::to_string(r.flux) + "stream.csv";
        std::ofstream csv(nom);
        if (!csv) mp2::echec("Ecriture impossible : " + nom);
        char ligne[256];
        csv << "MP2_TOKEN,SEED,version,streams,B,repetitions,batch_ms_mean,batch_ms_min,throughput_channels_per_s\n";
        std::snprintf(ligne, sizeof(ligne), "%s,%s,V4,%d,%d,%d,%.6f,%.6f,%.1f\n", id.jeton.c_str(), id.graine.c_str(), r.flux, B,
            repetitions, r.moyenne_ms, r.min_ms, debit);
        csv << ligne;
        std::printf("streams=%d  lot=%.4f ms (min %.4f)  debit=%.0f canaux/s\n", r.flux, r.moyenne_ms, r.min_ms, debit);
    }

    const std::string nomResume = dossierCsv + "/v4_throughput_summary.csv";
    std::ofstream resume(nomResume);
    if (!resume) mp2::echec("Ecriture impossible : " + nomResume);
    resume << "MP2_TOKEN,SEED,streams,B,batch_ms_mean,throughput_channels_per_s,speedup_vs_1stream\n";
    for (const auto& r : resultats) {
        char ligne[256];
        std::snprintf(ligne, sizeof(ligne), "%s,%s,%d,%d,%.6f,%.1f,%.3f\n", id.jeton.c_str(), id.graine.c_str(), r.flux, B,
            r.moyenne_ms, 1000.0 * B / r.moyenne_ms, resultats[0].moyenne_ms / r.moyenne_ms);
        resume << ligne;
    }

    for (auto& c : canaux)
        for (float* p : {c.H, c.Ht, c.A, c.Ainv2}) verifier(cudaFree(p), "Liberation");
    verifier(cudaFreeHost(hoteH), "Liberation hote");
    verifier(cudaFreeHost(hoteSortie), "Liberation hote");
    return EXIT_SUCCESS;
}
