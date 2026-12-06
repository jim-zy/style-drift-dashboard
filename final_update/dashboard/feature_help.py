"""Plain-language explanations for the dashboard's 27 feature labels.

These are reading aids; the saved feature catalog retains the exact formulas.
"""


FEATURE_HELP = {
    "POS:ADJ": {
        "meaning": "How often the text uses adjectives: words that describe a person, thing or idea.",
        "example": 'In "a quiet room", "quiet" describes the room.',
    },
    "POS:ADP": {
        "meaning": (
            "How often the text uses words that express a relationship within a sentence, "
            "such as place, time or direction. In English, these are usually prepositions."
        ),
        "example": '"On" in "on the table" shows place; "after" in "after lunch" shows time.',
    },
    "POS:ADV": {
        "meaning": "How often the text uses adverbs: words that describe how, when or how strongly something happens.",
        "example": 'In "She spoke softly", "softly" tells us how she spoke.',
    },
    "POS:AUX": {
        "meaning": "How often the text uses helping verbs to express time, possibility or necessity alongside another verb.",
        "example": 'In "She has left" and "She can swim", "has" and "can" are helping verbs.',
    },
    "POS:CCONJ": {
        "meaning": "How often the text uses words that join equal parts of a sentence, such as words, phrases or statements.",
        "example": 'In "tea and coffee", "and" joins two things.',
    },
    "POS:DET": {
        "meaning": "How often the text uses words before nouns to show which thing, or what amount, is meant.",
        "example": 'In "the book" and "this book", "the" and "this" introduce the noun.',
    },
    "POS:INTJ": {
        "meaning": "How often the text uses short expressions of emotion, reaction or greeting.",
        "example": '"Wow!" expresses surprise; "Oh!" can express a sudden realization.',
    },
    "POS:NOUN": {
        "meaning": "How often the text uses general names for people, places, things or ideas.",
        "example": '"Teacher", "city" and "freedom" are common nouns.',
    },
    "POS:NUM": {
        "meaning": "How often the text uses numbers to express a quantity or numerical value.",
        "example": '"Three" in "three books" and "3" in "3 books" express a quantity.',
    },
    "POS:PART": {
        "meaning": "How often the text uses small words or word parts that add a grammatical meaning, such as negation or possession.",
        "example": '"Not" in "do not go" makes the statement negative; "to" in "to swim" introduces a verb.',
    },
    "POS:PRON": {
        "meaning": "How often the text uses words that refer to someone or something without repeating the name.",
        "example": 'In "Maya arrived. She smiled", "she" refers to Maya.',
    },
    "POS:PROPN": {
        "meaning": "How often the text uses specific names of people, places or organizations.",
        "example": '"Maya", "London" and "Google" are proper names.',
    },
    "POS:PUNCT": {
        "meaning": "How often the text uses punctuation marks to separate ideas, show pauses or mark sentence endings.",
        "example": 'In "Wait, really?", the comma marks a pause and the question mark ends a question.',
    },
    "POS:SCONJ": {
        "meaning": "How often the text uses words that connect a supporting idea to the main statement, showing a reason, condition or time.",
        "example": 'In "We stayed because it rained", "because" introduces the reason.',
    },
    "POS:SYM": {
        "meaning": "How often the text uses symbols that stand for things such as money or mathematical operations.",
        "example": '"$" in "$5" marks currency; "+" in "2 + 3" marks addition.',
    },
    "POS:VERB": {
        "meaning": "How often the text uses main verbs to express actions, events or states.",
        "example": 'In "They run" and "She knows", "run" and "knows" are main verbs.',
    },
    "POS:X": {
        "meaning": "How often the text contains items whose grammatical role cannot be assigned to a usual word category.",
        "example": 'An unclear fragment such as "asdf" may fall here, depending on its context.',
    },
    "Mean tree depth": {
        "meaning": "The typical number of grammatical layers within a sentence. More layers mean that words and phrases depend on other words and phrases through a longer chain.",
        "example": '"The cat slept" is simpler than "The cat that chased the mouse slept".',
    },
    "Max tree depth": {
        "meaning": "The greatest number of grammatical layers found in any one sentence. It highlights the most deeply built sentence in the text.",
        "example": '"The cat that chased the mouse that stole the cheese slept" has several nested layers.',
    },
    "Mean dep distance": {
        "meaning": "How far apart grammatically connected words usually appear in a sentence. A larger value means those connections tend to span more intervening words.",
        "example": '"Birds sing" keeps the subject and verb close; "Birds in the tall oak tree sing" separates them.',
    },
    "Clauses per sent": {
        "meaning": "How often sentences contain extra clauses that add a reason, description or other supporting idea to the main statement.",
        "example": 'In "We stayed because it rained", "because it rained" adds an extra clause.',
    },
    "Tokens per sent": {
        "meaning": "The average size of a sentence. Higher values usually indicate longer sentences with more material in them.",
        "example": '"Birds sing" is shorter than "The birds in the garden sing every morning".',
    },
    "TTR@50": {
        "meaning": "How varied the vocabulary is in the opening 50 words, or the whole text if it is shorter. Higher values mean less repetition of the same words.",
        "example": '"Cats chase mice" has more word variety than "Cats chase cats".',
    },
    "Mean sent len": {
        "meaning": "The average sentence length in words. It shows whether the text generally uses short or long sentences.",
        "example": 'A text with sentences of 5 and 15 words has an average sentence length of 10 words.',
    },
    "Sent len std": {
        "meaning": "How much sentence lengths vary within the text. Higher values mean a greater mix of short and long sentences.",
        "example": 'Sentences of 5 and 25 words vary more than sentences of 14 and 16 words.',
    },
    "Punctuation rate": {
        "meaning": "How heavily the text uses marks such as commas, quotation marks, parentheses and dashes within its sentences.",
        "example": '"Yes," she said—quietly.',
    },
    "Function-word rate": {
        "meaning": "How often the text uses common connecting and grammatical words, such as "
                   '"the", "of", "and" or "is", that help hold a sentence together.',
        "example": 'In "The cat is on the mat", "the", "is" and "on" provide the grammatical links.',
    },
}
