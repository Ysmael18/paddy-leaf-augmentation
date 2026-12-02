"""Management advice for each class the model can predict.
Paraphrased from the extension sources listed per entry (searched Dec 2026). It names no pesticide
products or doses on purpose: those depend on local rules, so farmers should ask their local agriculture office."""

ADVICE = {
    "bacterial_leaf_blight": {
        "name": "Bacterial leaf blight", "type": "Bacterial disease", "evidence": "Moderate",
        "look_for": [
            "Water-soaked to yellowish stripes that start at leaf tips or edges and grow longer, with wavy edges.",
            "Milky or yellow droplets of ooze on young lesions.",
            "Wavy lesion edges point to blight. Straight edges point to bacterial leaf streak.",
        ],
        "do": [
            "Use resistant varieties. This is the most effective and most widely used control.",
            "Keep fields clean: remove weed hosts (especially Leersia grasses), rice straw, ratoons and volunteer seedlings.",
            "Use seed from healthy plants and avoid clipping seedling leaves at transplanting.",
            "Keep shallow water in nursery beds and drain fields well, because floodwater spreads the bacteria.",
            "Avoid too much nitrogen fertiliser and keep proper plant spacing.",
            "After harvest, plough stubble and straw into the soil.",
        ],
        "note": "Copper compounds and antibiotics have not been shown to work well against this disease, so cultural practices and resistant varieties matter most.",
        "sources": [("PhilRice: Bacterial leaf blight", "https://dbmp.philrice.gov.ph/CPD/BLB/BLB.html"),
                    ("Pacific Pests, Pathogens & Weeds fact sheet 418", "https://apps.lucidcentral.org/ppp/text/web_full/entities/rice_bacterial_leaf_blight_418.htm")],
    },
    "bacterial_leaf_streak": {
        "name": "Bacterial leaf streak", "type": "Bacterial disease", "evidence": "Limited",
        "look_for": [
            "Narrow, dark-green, water-soaked streaks between the leaf veins that later turn yellow-orange to brown.",
            "Amber droplets of bacterial ooze on the streaks.",
            "Straight lesion edges (blight has wavy edges). The two are hard to tell apart late in the disease.",
        ],
        "do": [
            "Use clean seed and resistant or tolerant varieties where available.",
            "Apply the same practices used against bacterial leaf blight: field sanitation, good drainage and balanced nitrogen.",
            "Control insects that damage leaves (hispa beetles, leaf rollers, leaf folders), because the bacteria enter through these wounds.",
            "Plough in straw and stubble after harvest.",
        ],
        "note": "Little research tests control methods for this disease specifically. The advice above borrows from other rice bacterial diseases, so ask your local agriculture office.",
        "sources": [("Oregon State University: Bacterial leaf streak of rice", "https://bpp.oregonstate.edu/sites/agscid7/files/bpp/attachments/bacterial-leaf-streak-of-rice.pdf"),
                    ("Hata et al. (2021), Streptomyces and bacterial leaf streak", "https://pmc.ncbi.nlm.nih.gov/articles/PMC8053841")],
    },
    "bacterial_panicle_blight": {
        "name": "Bacterial panicle blight", "type": "Bacterial disease (seed-borne)", "evidence": "Limited",
        "look_for": [
            "Empty or poorly filled grains and aborted seeds, with brown spots or discolouration on the panicle.",
            "Damage can look like wind damage or water stress, so check other plants and the panicles themselves.",
            "This is mainly a panicle disease, so a leaf photo alone may not show it well.",
        ],
        "do": [
            "Plant clean seed and use seed treatment that sterilises seed, if available locally.",
            "Choose partially resistant varieties. No variety is fully resistant.",
            "Ask your extension office about planting date, nitrogen rate, seeding rate and water management, which have been studied as factors.",
        ],
        "note": "No fully effective control is known, and the disease cycle is not fully understood. Prevention starts with clean seed.",
        "sources": [("Ham et al. (2011), Burkholderia glumae review", "https://www.pubmed.gov/21453428/"),
                    ("University of Arkansas: Bacterial panicle blight of rice", "https://www.uaex.uada.edu/publications/pdf/FSA-7580.pdf")],
    },
    "blast": {
        "name": "Rice blast", "type": "Fungal disease", "evidence": "Strong",
        "look_for": [
            "Oval or diamond-shaped spots, 5 to 15 mm, with whitish-grey centres and dark brown borders. Spots can merge and kill the leaf.",
            "Rot at stem nodes and at the neck below the flower head.",
            "Worse in frequent, prolonged showers, high humidity and temperatures around 24 to 28 degrees C.",
        ],
        "do": [
            "Grow resistant varieties. New fungus strains can overcome resistance, so rotate varieties over time.",
            "Split nitrogen fertiliser into two or three applications instead of one large one.",
            "Where you can choose the planting date, avoid flowering during very humid periods.",
            "Plant at the same time as neighbouring farmers, so blast does not pass from older to younger crops.",
            "Remove or plough in infected straw and stubble after harvest.",
        ],
        "note": "Fungicides exist, but cost and availability often rule them out for smallholders. Ask your local agriculture office whether and when to use them.",
        "sources": [("Pacific Pests, Pathogens & Weeds fact sheet 252 (draws on IRRI Rice Knowledge Bank)", "https://apps.lucidcentral.org/ppp/text/web_full/entities/rice_blast_252.htm")],
    },
    "brown_spot": {
        "name": "Brown spot", "type": "Fungal disease", "evidence": "Moderate",
        "look_for": [
            "Circular to oval brown spots with light brown or grey centres and dark brown margins on leaves.",
            "Seedlings can show small brown spots on the sheaths. Grains can show brown 'eye-spots'.",
            "More severe in poor soils, in dryland rice, and when humidity stays high for days.",
        ],
        "do": [
            "Fix soil fertility: apply fertiliser at recommended rates, because low nutrient levels go with more disease.",
            "Use healthy seed. Hot-water seed treatment is a recognised option (the fact sheet gives 53 to 54 degrees C for 10 to 12 minutes), but ask your extension office before trying it, since too much heat harms seed.",
            "Collect straw and debris after harvest and burn it or plough everything into the soil.",
            "Use resistant or tolerant varieties and keep water supply steady.",
        ],
        "note": "Brown spot looks similar to blast. Its spots usually appear later and are more regular in shape, with lighter centres.",
        "sources": [("Pacific Pests, Pathogens & Weeds fact sheet 427", "https://apps.lucidcentral.org/pppw_v10/text/web_full/entities/rice_brown_leaf_spot_427.htm"),
                    ("Kabore et al. (2025), Brown spot of rice review", "https://agris.fao.org/search/fr/records/68b6d057e9012aa507f277e1")],
    },
    "dead_heart": {
        "name": "Dead heart (stem borer damage)", "type": "Insect damage, not an infection", "evidence": "Strong",
        "look_for": [
            "The central leaf whorl turns brown, dries and dies, and can be pulled out by hand.",
            "Tiny holes and insect droppings on the tillers.",
            "At the later stage, the same pest causes 'whiteheads': whitish panicles with empty grains.",
        ],
        "do": [
            "Plant at the right time so the crop is harvested before stem borer numbers peak, and plant together with neighbours after a fallow period.",
            "Use resistant varieties and change variety every two to four seasons.",
            "Protect natural enemies of the borer, which help control it.",
            "Do not spray insecticide within 40 days of planting. Early damage is usually made up by extra tillers.",
            "Once whiteheads appear, spraying no longer helps.",
            "After harvest, turn the soil right away to kill larvae and pupae.",
        ],
        "note": "PhilRice advises using insecticide only when egg masses reach about 1 to 2 per square metre. Ask your local agriculture office which product is allowed and safe for you.",
        "sources": [("PhilRice: Yellow and white rice stemborers", "https://dbmp.philrice.gov.ph/CPD/Stemborer/Stemborers.html")],
    },
    "downy_mildew": {
        "name": "Downy mildew", "type": "Oomycete (water mould) disease", "evidence": "Limited",
        "look_for": [
            "Stunted, yellowing plants with unusual tillering or twisted, thickened leaves.",
            "Affected plants often appear in patches, especially where water stands.",
        ],
        "do": [
            "Improve drainage and avoid standing water, because the pathogen's spores swim in water.",
            "Remove affected plants and keep the field and its edges clean.",
            "Ask your extension office about local recommendations and resistant varieties.",
        ],
        "note": "Evidence for rice is thin. This advice draws on extension guidance for the same pathogen on other cereals, so treat it as general and ask local experts.",
        "sources": [("TNAU Agritech Portal: Downy mildew (Sclerophthora macrospora) in a related cereal", "https://agritech.tnau.ac.in/crop_protection/ragi_diseases/crop_prot_crop%20diseases_cereals_ragi_5.html"),
                    ("University of Arkansas: Downy mildew in wheat", "https://www.uaex.uada.edu/yard-garden/plant-health-clinic/docs/2008_Plant_Health_Clinic_Newsletters/Plant%20Health%20Clinic%20Newsletter-Issue%208.pdf")],
    },
    "hispa": {
        "name": "Rice hispa", "type": "Insect pest (beetle)", "evidence": "Moderate",
        "look_for": [
            "White, parallel streaks where adults scrape the leaf surface.",
            "Blisters near leaf tips where the grubs mine inside the leaf. Badly hit leaves turn whitish and papery.",
            "Small, spiny, dark blue-black beetles on the leaves.",
        ],
        "do": [
            "Do not over-fertilise. When hispa is heavy, skip the nitrogen top-dressing.",
            "Collect adult beetles with a sweep net and destroy them, and keep doing this.",
            "Clip and destroy leaf tips with grubs.",
            "Remove ratoons and volunteer rice in the crop-free season, so beetles cannot survive and multiply.",
            "Count beetles before spraying. TNAU lists a threshold of about 2 adults per hill.",
        ],
        "note": "Hispa feeding wounds can let bacterial leaf streak in. Ask your local agriculture office which insecticide, if any, is allowed and safe.",
        "sources": [("TNAU Agritech Portal: Rice hispa", "https://agritech.tnau.ac.in/crop_protection/rice/crop_prot_crop_insectpest%20_cereals_paddy_m9.html"),
                    ("NBAIR: Spiny beetle (rice hispa)", "https://databases.nbair.res.in/rice/pest_description.php?user_id=7")],
    },
    "normal": {
        "name": "Healthy leaf", "type": "No disease pattern found", "evidence": "Not applicable",
        "look_for": [
            "The model found no sign of the nine diseases it knows on this photo.",
            "It can still be wrong, and it cannot see problems outside the photo, such as panicle diseases or nutrient shortages.",
        ],
        "do": [
            "Keep checking your field regularly, including leaf undersides, stems and panicles.",
            "If you see spots, streaks, yellowing or insect damage, photograph it and check again or ask your local agriculture office.",
        ],
        "note": "",
        "sources": [],
    },
    "tungro": {
        "name": "Tungro", "type": "Virus disease spread by green leafhoppers", "evidence": "Strong",
        "look_for": [
            "Yellow to orange leaf discolouration, stunted plants and fewer tillers.",
            "Sterile or partly filled grains.",
            "It can be confused with nutrient problems and other virus diseases.",
        ],
        "do": [
            "There is no cure for an infected plant, so prevention is the main tool.",
            "Grow tungro-resistant or leafhopper-resistant varieties. They exist for the Philippines and are the most economical choice.",
            "Plant when leafhoppers are not abundant, and plant at the same time as neighbours.",
            "Transplant older seedlings, apply nitrogen only as needed, and control weeds in and around the field.",
            "Plough infected stubble right after harvest to remove virus sources and leafhopper breeding sites. Rotate with a non-rice crop where possible.",
        ],
        "note": "Spraying against leafhoppers alone often fails, because the insects keep arriving from surrounding fields and spread the virus quickly. Ask your local agriculture office about local recommendations.",
        "sources": [("Lucid key server: Tungro (IRRI Rice Knowledge Bank content)", "https://keyserver.lucidcentral.org/key-server/data/0e090d01-0209-460e-810c-0d060708030c/media/Html/Tungro.htm"),
                    ("Green leafhopper control practices (IRRI Rice Knowledge Bank list, as reproduced by FMC Philippines)", "https://ag.fmc.com/ph/en/pests-diseases/insect-control/green-leafhopper")],
    },
}
