// Programme hote V1.
// Usage : mp2_v1.exe <dossier_reference> <dossier_sorties> <fichier_identite> <csv_temps> [repetitions]
#include <cmath>
#include <functional>

#include <exception>
#include <string>

#include "../../common/mp2_common.h"
#include "../../common/mp2_identity.h"
#include "v1_kernels.h"

using mp2::KU;
using mp2::NBS;
using mp2::verifier;

namespace {

float* allouer(size_t elements, const char* nom)
{
    float* p = nullptr;
    verifier(cudaMalloc(&p, elements * sizeof(float)), nom);
    return p;
}

std::vector<float> rapatrier(const float* d, size_t elements)
{
    std::vector<float> v(elements);
    verifier(cudaMemcpy(v.data(), d, elements * sizeof(float), cudaMemcpyDeviceToHost), "Copie D2H");
    return v;
}

// Temps moyen (ms) de 'travail', mesure par deux evenements CUDA autour de 'repetitions' executions.
float chronometrer(int repetitions, const std::function<void()>& travail)
{
    cudaEvent_t debut, fin;
    verifier(cudaEventCreate(&debut), "Creation evenement");
    verifier(cudaEventCreate(&fin), "Creation evenement");
    verifier(cudaDeviceSynchronize(), "Synchronisation avant mesure");
    verifier(cudaEventRecord(debut), "Debut mesure");
    for (int r = 0; r < repetitions; ++r) travail();
    verifier(cudaEventRecord(fin), "Fin mesure");
    verifier(cudaGetLastError(), "Lancements mesures");
    verifier(cudaEventSynchronize(fin), "Attente fin mesure");
    float ms = 0.0f;
    verifier(cudaEventElapsedTime(&ms, debut, fin), "Lecture duree");
    verifier(cudaEventDestroy(debut), "Liberation evenement");
    verifier(cudaEventDestroy(fin), "Liberation evenement");
    return ms / static_cast<float>(repetitions);
}

// Reference CPU en double : controle rapide a l'execution. La validation officielle reste celle de MATLAB.
void controleCPU(const std::vector<float>& H, const std::vector<float>& Ainv2)
{
    std::vector<double> A(KU * KU, 0.0), T1(KU * KU, 0.0), ref(KU * KU, 0.0);
    for (int i = 0; i < KU; ++i)
        for (int j = 0; j < KU; ++j)
            for (int k = 0; k < NBS; ++k)
                A[i * KU + j] += static_cast<double>(H[k * KU + i]) * H[k * KU + j];
    double emax = 0.0, num = 0.0, den = 0.0;
    for (int i = 0; i < KU; ++i)
        for (int j = 0; j < KU; ++j) {
            const double dii = 1.0 / A[i * KU + i];
            const double djj = 1.0 / A[j * KU + j];
            ref[i * KU + j] = (i == j) ? dii : -dii * A[i * KU + j] * djj;
            const double ecart = Ainv2[i * KU + j] - ref[i * KU + j];
            emax = std::fmax(emax, std::fabs(ecart));
            num += ecart * ecart;
            den += ref[i * KU + j] * ref[i * KU + j];
        }
    std::printf("Controle CPU Ainv2 : Emax=%.6e Erel_F=%.6e\n", emax, std::sqrt(num / den));
}

} // namespace

int main(int argc, char* argv[])
{
    if (argc < 5 || argc > 6) {
        std::fprintf(stderr, "Utilisation : mp2_v1.exe <reference> <sorties> <identite> <csv_temps> [repetitions]\n");
        return EXIT_FAILURE;
    }
    const std::string reference = argv[1], sorties = argv[2], fichierTemps = argv[4];
    const int repetitions = (argc == 6) ? std::atoi(argv[5]) : 100;
    if (repetitions < 1) mp2::echec("Nombre de repetitions invalide.");

    const mp2::Identite id = mp2::lireIdentite(argv[3]);
    std::printf("MP2_TOKEN=%s,SEED=%s\n", id.jeton.c_str(), id.graine.c_str());
    // Controle facultatif : si GEI1084_PC8 est definie localement, l'identite derivee doit egaler celle du fichier.
    if (std::getenv("GEI1084_PC8") != nullptr) {
        try {
            const Mp2Identity calculee = mp2_identity_from_env();
            if (calculee.token != id.jeton || std::to_string(calculee.seed) != id.graine) {
                mp2::echec("L'identite calculee differe de celle de MP2_identity.txt.");
            }
            std::printf("Identite verifiee avec GEI1084_PC8.\n");
        } catch (const std::exception& erreur) {
            mp2::echec(erreur.what());
        }
    }

    cudaDeviceProp gpu{};
    verifier(cudaGetDeviceProperties(&gpu, 0), "Proprietes du GPU");
    std::printf("GPU=%s,CC=%d.%d,SM=%d\n", gpu.name, gpu.major, gpu.minor, gpu.multiProcessorCount);

    const std::vector<float> H = mp2::lireFloat(reference + "/H.bin", NBS * KU);

    // Tous les tampons sont alloues une fois ; les intermediaires ne quittent pas le GPU.
    float* dH = allouer(NBS * KU, "Allocation H");
    float* dHt = allouer(KU * NBS, "Allocation Ht");
    float* dA = allouer(KU * KU, "Allocation A");
    float* dDinv = allouer(KU * KU, "Allocation Dinv");
    float* dE = allouer(KU * KU, "Allocation E");
    float* dT1 = allouer(KU * KU, "Allocation T1");
    float* dT2 = allouer(KU * KU, "Allocation T2");
    float* dAinv2 = allouer(KU * KU, "Allocation Ainv2");

    auto h2d = [&] {
        verifier(cudaMemcpy(dH, H.data(), H.size() * sizeof(float), cudaMemcpyHostToDevice), "Copie H2D");
    };
    auto transposition = [&] { lancerTransposee(dH, dHt, NBS, KU); };
    auto gram = [&] { lancerProduit(dHt, dH, dA, KU, NBS, KU); };
    auto decomposition = [&] { lancerDecomposition(dA, dDinv, dE, KU); };
    auto produitT1 = [&] { lancerProduit(dDinv, dE, dT1, KU, KU, KU); };
    auto produitT2 = [&] { lancerProduit(dT1, dDinv, dT2, KU, KU, KU); };
    auto difference = [&] { lancerSoustraction(dDinv, dT2, dAinv2, KU); };
    auto chaine = [&] { transposition(); gram(); decomposition(); produitT1(); produitT2(); difference(); };

    // Echauffement : une chaine complete.
    h2d();
    chaine();
    verifier(cudaGetLastError(), "Lancement de la chaine");
    verifier(cudaDeviceSynchronize(), "Execution de la chaine");

    struct Mesure { const char* nom; float ms; };
    std::vector<Mesure> mesures;
    mesures.push_back({"H2D_H", chronometrer(repetitions, h2d)});
    // Chaque etape est repetee seule : ses entrees sont deja presentes sur le GPU.
    mesures.push_back({"transposee", chronometrer(repetitions, transposition)});
    mesures.push_back({"gram_A", chronometrer(repetitions, gram)});
    mesures.push_back({"decomposition_Dinv_E", chronometrer(repetitions, decomposition)});
    mesures.push_back({"produit_T1", chronometrer(repetitions, produitT1)});
    mesures.push_back({"produit_T2", chronometrer(repetitions, produitT2)});
    mesures.push_back({"soustraction", chronometrer(repetitions, difference)});
    mesures.push_back({"chaine_noyaux", chronometrer(repetitions, chaine)});
    std::vector<float> resultat(KU * KU);
    mesures.push_back({"bout_en_bout_H2D_noyaux_D2H", chronometrer(repetitions, [&] {
        h2d();
        chaine();
        verifier(cudaMemcpy(resultat.data(), dAinv2, resultat.size() * sizeof(float), cudaMemcpyDeviceToHost),
            "Copie D2H");
    })});

    // Rapatriement des intermediaires uniquement pour la validation (hors mesures).
    const auto Dinv = rapatrier(dDinv, KU * KU);
    const auto T1 = rapatrier(dT1, KU * KU);
    const auto T2 = rapatrier(dT2, KU * KU);
    const auto Ainv2 = rapatrier(dAinv2, KU * KU);
    mp2::ecrireFloat(sorties + "/Dinv.bin", Dinv);
    mp2::ecrireFloat(sorties + "/T1.bin", T1);
    mp2::ecrireFloat(sorties + "/T2.bin", T2);
    mp2::ecrireFloat(sorties + "/Ainv2.bin", Ainv2);
    controleCPU(H, Ainv2);

    std::ofstream csv(fichierTemps);
    if (!csv) mp2::echec("Ecriture impossible : " + fichierTemps);
    csv << "MP2_TOKEN,SEED,version,stage,repetitions,time_ms_mean\n";
    for (const auto& m : mesures) {
        char valeur[32];
        std::snprintf(valeur, sizeof(valeur), "%.6f", m.ms);
        csv << id.jeton << ',' << id.graine << ",V1," << m.nom << ',' << repetitions << ',' << valeur << '\n';
        std::printf("%-30s %s ms\n", m.nom, valeur);
    }

    for (float* p : {dH, dHt, dA, dDinv, dE, dT1, dT2, dAinv2}) verifier(cudaFree(p), "Liberation");
    return EXIT_SUCCESS;
}
