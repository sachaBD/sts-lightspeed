#include "combat/BattleContext.h"
#include "game/GameContext.h"
#include <iostream>
#include <stdexcept>

namespace {
using namespace sts;

void require(bool ok, const char *message) {
    if (!ok) throw std::runtime_error{message};
}

BattleContext fixture(std::uint64_t seed) {
    GameContext game{CharacterClass::IRONCLAD, seed, 20};
    BattleContext state;
    state.init(game, MonsterEncounter::JAW_WORM);
    state.potions.fill(Potion::EMPTY_POTION_SLOT);
    state.potions[0] = state.potions[1] = Potion::POWER_POTION;
    state.potionCount = 2;
    return state;
}

std::array<CardId, 3> offer(BattleContext state, int slot) {
    state.drinkPotion(slot);
    require(state.cardSelectInfo.cardSelectTask == CardSelectTask::DISCOVERY, "Power Potion must offer cards");
    return state.cardSelectInfo.discovery_Cards();
}

// The offer does not depend on what used the other streams before the potion was drunk.
void sameOfferWhenever() {
    for (std::uint64_t seed = 1; seed <= 16; ++seed) {
        auto now = fixture(seed);
        auto later = now;
        for (int i = 0; i < 7; ++i) later.cardRandomRng.random(99);
        later.potionRng.random(99);
        require(offer(now, 0) == offer(later, 0), "a potion's offer must not depend on when it is drunk");
    }
}

// Worlds with different streams, and different slots, see different offers.
void differentAcrossWorldsAndSlots() {
    int worldsDiffer = 0, slotsDiffer = 0;
    for (std::uint64_t seed = 1; seed <= 16; ++seed) {
        const auto state = fixture(seed);
        worldsDiffer += offer(state, 0) != offer(fixture(seed + 100), 0);
        slotsDiffer += offer(state, 0) != offer(state, 1);
    }
    require(worldsDiffer >= 12, "different fight seeds must usually give different offers");
    require(slotsDiffer >= 12, "two potions of one kind must usually give different offers");
}

// Turned off, offers come from cardRandomRng as in the game.
void gameRollsWhenOff() {
    BattleContext::fixedPotionRolls = false;
    int differ = 0;
    for (std::uint64_t seed = 1; seed <= 16; ++seed) {
        auto now = fixture(seed);
        auto later = now;
        later.cardRandomRng.random(99);
        differ += offer(now, 0) != offer(later, 0);
    }
    BattleContext::fixedPotionRolls = true;
    require(differ >= 12, "with fixed rolls off, the offer must follow cardRandomRng");
}
}  // namespace

int main() {
    sameOfferWhenever();
    differentAcrossWorldsAndSlots();
    gameRollsWhenOff();
    std::cout << "potion rolls tests passed\n";
}
