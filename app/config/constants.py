from enum import Enum

class ACCESS_LEVEL(str, Enum):
    def __str__(self) -> str:
        return super().__str__()

    SUPER_ADMIN = "Super Admin"
    ADMIN = "Admin"
    AGENT = "Agent"

LANGUAGE_MAP = {
    "e": "spanish",   # Spanish
    "h": "hindi",   # Hindi
    "f": "french",  #French
    "j": "japanese",  #japanese
    "i": "italy",      #italy
    "z": "chinese",  #chinese
    "a":"english",
    
}
