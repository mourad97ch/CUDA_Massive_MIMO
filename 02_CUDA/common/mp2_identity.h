// Identite reproductible du mini-projet 2 : MP2_TOKEN et SEED.
//
// Provenance : adaptation de lab6_identity.h, fichier fourni par l'enseignant pour le laboratoire 6 de GEI1084.
// Modifications : noms (Mp2Identity, mp2_identity_from_env), prefixe du jeton "MP2-" au lieu de "L6-",
// suppression de shiftA et shiftB. La formule de l'empreinte et de la graine est celle du laboratoire 6.
// Aucune formule propre au MP2 n'a ete trouvee dans les documents fournis : regle a confirmer avec l'enseignant.
//
// Les 8 chiffres du code permanent sont lus dans la variable d'environnement GEI1084_PC8. Ils ne sont jamais
// affiches ni ecrits.
#pragma once
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>

struct Mp2Identity { uint32_t hash, seed; std::string token; };

inline Mp2Identity mp2_identity_from_env(){
 const char* pc=std::getenv("GEI1084_PC8");
 if(!pc || std::strlen(pc)!=8) throw std::runtime_error("Set GEI1084_PC8 to the 8-digit part of your permanent code.");
 for(int i=0;i<8;++i) if(pc[i]<'0'||pc[i]>'9') throw std::runtime_error("GEI1084_PC8 must contain exactly eight digits.");
 uint32_t h=2166136261u; for(int i=0;i<8;++i){ h^=static_cast<uint8_t>(pc[i]); h*=16777619u; }
 Mp2Identity id{}; id.hash=h; id.seed=(h^0x6A09E667u)&0x7fffffffu;
 std::ostringstream oss; oss<<"MP2-"<<std::uppercase<<std::hex<<std::setw(8)<<std::setfill('0')<<h; id.token=oss.str(); return id;
}
inline void mp2_print_identity(const Mp2Identity&id){ std::cout<<"MP2_TOKEN="<<id.token<<",SEED="<<id.seed<<"\n"; }
