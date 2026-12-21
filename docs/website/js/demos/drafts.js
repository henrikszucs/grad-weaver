// The demos that are planned and not built yet, the most basic first, then ones from daily life:
// a title and a short description each, shown with the label "Coming soon" (`draft`). Such an
// entry has no module, so its page loads nothing. When a demo is built, its entry moves to DEMOS
// (index.js), with `ask`, `download` and `load`.

export const DRAFTS = [
    {
        "slug": "line",
        "title": "Draw a line through points",
        "icon": "show_chart",
        "groups": ["regression"],
        "description": "Click to place some points, and watch the smallest model there is find the best line through them."
    },
    {
        "slug": "two-colours",
        "title": "Two colours",
        "icon": "scatter_plot",
        "groups": ["classification"],
        "description": "Place red and blue points, and watch a small network learn where one colour ends and the other begins."
    },
    {
        "slug": "penguins",
        "title": "Which penguin is it?",
        "icon": "straighten",
        "groups": ["tabular", "classification"],
        "description": "Set the size of the beak, the flippers and the body, and a small network says which of three kinds of penguin it is."
    },
    {
        "slug": "house-prices",
        "title": "What is a house worth?",
        "icon": "home",
        "groups": ["tabular", "regression"],
        "description": "Change the place, the age and the number of rooms, and see how the guessed price goes up or down."
    },
    {
        "slug": "spam",
        "title": "Spam or not?",
        "icon": "mark_email_unread",
        "groups": ["text", "classification"],
        "description": "Type a message, and a network says whether it looks like spam, and which words made it think so."
    },
    {
        "slug": "reviews",
        "title": "Happy or unhappy customer?",
        "icon": "reviews",
        "groups": ["text", "classification"],
        "description": "Write a short review of a film or a shop, and see whether the network reads it as good or bad."
    },
    {
        "slug": "clean-air",
        "title": "How clean will the air be?",
        "icon": "air",
        "groups": ["tabular", "regression"],
        "description": "From the weather and the air of the last hours, a network guesses how clean the air of a big city will be next."
    },
    {
        "slug": "faulty-machine",
        "title": "Find the faulty machine",
        "icon": "build",
        "groups": ["tabular", "classification"],
        "description": "Most machines run well, and a few are about to break. See how a network finds the few in a long list of measurements."
    },
    {
        "slug": "camera",
        "title": "Teach it with your camera",
        "icon": "photo_camera",
        "groups": ["image", "classification"],
        "description": "Show your camera two or three things, such as a cup and a book, and train a network to tell them apart. The pictures stay on your device."
    },
    {
        "slug": "cat-or-dog",
        "title": "Cat or dog?",
        "icon": "pets",
        "groups": ["image", "classification"],
        "description": "Choose a photo of a pet, and a network says whether it is a cat or a dog, and how sure it is."
    },
    {
        "slug": "clean-picture",
        "title": "Clean up a noisy picture",
        "icon": "auto_fix_high",
        "groups": ["image", "regression"],
        "description": "Add grain to a picture, like in a photo taken in the dark, and let a network take it away again."
    },
    {
        "slug": "finish-my-sentence",
        "title": "Finish my sentence",
        "icon": "edit_note",
        "groups": ["text", "generation"],
        "description": "Write the first words, and a small language model goes on, one piece at a time. See what else it could have written."
    }
].map((entry) => ({ ...entry, "draft": true }));
