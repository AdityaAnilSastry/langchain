from langchain_experimental.text_splitter import SemanticChunker
from langchain_huggingface import HuggingFaceEmbeddings

embeddings = HuggingFaceEmbeddings(model="sentence-transformers/all-MiniLM-L6-v2")

splitter = SemanticChunker(
    embeddings,
    breakpoint_threshold_type="standard_deviation",
    breakpoint_threshold_amount=1.0,
)

text = """

The 28 States of India

Andhra Pradesh
Located along the southeastern coast of India bordering the Bay of Bengal, Andhra Pradesh is a major agricultural and maritime hub known as the "Rice Bowl of India." Its landscape features the fertile deltas of the Godavari and Krishna rivers alongside the Eastern Ghats mountain range. Telugu is the primary language, and the state is famous for its classical Kuchipudi dance, spicy cuisine, and ancient temples such as the Tirumala Venkateswara Temple in Tirupati. Visakhapatnam serves as a vital port city and industrial center, while Amaravati is being developed as its planned legislative capital.
Arunachal Pradesh
Nestled in the far northeastern corner of India, Arunachal Pradesh is known as the "Land of the Dawn-Lit Mountains." Sharing international borders with Bhutan, China, and Myanmar, it boasts rugged Himalayan terrain, dense evergreen forests, and extraordinary biodiversity. The state is home to dozens of distinct indigenous tribes, each preserving unique languages, festivals, and handloom traditions. Tawang Monastery, the largest Buddhist monastery in India, sits high in its mountains, drawing visitors for its spiritual significance and dramatic alpine scenery.
Assam
Situated in the northeastern floodplains of the mighty Brahmaputra and Barak rivers, Assam is world-renowned for its lush tea plantations, silk production, and rich wildlife. Kaziranga National Park, a UNESCO World Heritage Site, protects two-thirds of the world's population of the endangered Indian one-horned rhinoceros. Assamese is the major language, and cultural life revolves around vibrant festivals like Bihu, traditional Xattriya dance, and riverine heritage centered around Guwahati and Majuli, one of the world's largest river islands.
Bihar
Located in the fertile Indo-Gangetic plain of eastern India, Bihar holds immense historical significance as the cradle of major ancient empires and religions. It was the center of the Maurya and Gupta empires and is the birthplace of Buddhism and Jainism, with Bodh Gaya marking the exact spot where Gautama Buddha attained enlightenment. Today, Bihar is characterized by dense agricultural activity, rich folk traditions such as Madhubani painting, and major cultural festivals like Chhath Puja, centered around its capital, Patna.
Chhattisgarh
Carved out of Madhya Pradesh in 2000, Chhattisgarh is a heavily forested, mineral-rich state in central India. Often called the "Rice Bowl of Central India," its economy relies heavily on steel production, power generation, and mining, while its dense jungles—covering over forty percent of the land—support vibrant tribal communities, particularly in the Bastar region. The state is dotted with dramatic waterfalls like Chitrakote, ancient temples, and distinctive tribal metalwork known as Dhokra art.
Goa
India's smallest state by area, Goa lies along the western Konkan coast overlooking the Arabian Sea. Famous for its palm-fringed beaches, laid-back lifestyle, and thriving tourism industry, Goa carries a unique cultural blend shaped by over four centuries of Portuguese colonial rule. Whitewashed Baroque churches in Old Goa stand alongside traditional Hindu temples, while Konkani language, seafood-rich cuisine, and lively music festivals define its coastal identity.
Gujarat
Positioned on India's westernmost coast with the longest coastline in the country, Gujarat is an economic powerhouse known for entrepreneurship, petrochemicals, textiles, and diamond polishing. Its geography spans from the arid salt marshes of the Rann of Kutch to the Gir Forest, the last natural habitat of the Asiatic lion. Gujarat is the birthplace of Mahatma Gandhi and Sardar Vallabhbhai Patel, and its culture shines through colorful Navratri Garba dances, vegetarian cuisine, and intricate stepwells.
Haryana
Surrounding New Delhi on three sides in northern India, Haryana is a prosperous agricultural and industrial state that played a pivotal role in India's Green Revolution. Historically, its plains witnessed the epic battles of Kurukshetra and Panipat. Today, cities like Gurugram and Faridabad have transformed into major corporate, information technology, and automobile manufacturing hubs, contrasting with the state's deeply rooted rural traditions and passion for Olympic wrestling and athletics.
Himachal Pradesh
Set entirely within the western Himalayas, Himachal Pradesh is celebrated for its snow-capped peaks, deep river valleys, and apple orchards. Popular hill stations like Shimla, Manali, and Dharamshala attract travelers for trekking, adventure sports, and Tibetan Buddhist culture, as Dharamshala serves as the residence of the Dalai Lama. Hydroelectric power and tourism anchor the state's economy alongside traditional Pahari art, wooden temple architecture, and wool weaving.
Jharkhand
Formed in 2000 from the southern portion of Bihar, Jharkhand—meaning "Land of Forests"—sits atop the mineral-rich Chota Nagpur Plateau. It holds vast reserves of coal, iron ore, copper, and mica, making industrial cities like Jamshedpur, Ranchi, and Bokaro vital to India's heavy industry. Beyond its mines and factories, Jharkhand features rolling hills, waterfalls, and deep indigenous Santhal, Munda, and Oraon traditions celebrated through Sohrai wall paintings and Chhau dance.
Karnataka
Stretching from the Arabian Sea coast across the Western Ghats onto the Deccan Plateau, Karnataka seamlessly blends ancient heritage with modern innovation. Its capital, Bengaluru, is India's premier technology and startup hub, often dubbed the "Silicon Valley of India." Historically, the state was ruled by powerful dynasties like the Chalukyas, Hoysalas, and the Vijayanagara Empire, leaving behind architectural marvels at Hampi, Badami, and Mysuru, alongside lush coffee plantations in Coorg.
Kerala
Tucked between the Western Ghats and the Arabian Sea on the southwestern Malabar Coast, Kerala is famous as "God's Own Country" for its palm-lined beaches, tranquil backwaters, and spice plantations. It consistently leads Indian states in literacy, healthcare, and human development indicators. Malayalam is the state language, and Kerala's cultural tapestry includes Kathakali dance-drama, Kalaripayattu martial arts, Ayurvedic wellness traditions, and vibrant Onam boat races.
Madhya Pradesh
Known as the "Heart of India" due to its central geographic location, Madhya Pradesh is a vast plateau rich in forests, wildlife reserves, and historical monuments. Iconic tiger reserves such as Kanha and Bandhavgarh draw wildlife enthusiasts from around the globe. The state also boasts three UNESCO World Heritage Sites: the erotic sandstone sculptures of Khajuraho, the ancient Buddhist stupas at Sanchi, and the prehistoric rock shelters of Bhimbetka.
Maharashtra
Situated in western and central India, Maharashtra is the nation's wealthiest and most industrialized state. Its capital, Mumbai, is India's financial nerve center, home to the Bombay Stock Exchange and the Bollywood film industry. Beyond the bustling metropolises of Mumbai and Pune, Maharashtra features the rugged Sahyadri mountains, the ancient rock-cut Buddhist and Hindu caves of Ajanta and Ellora, and a proud history tied to the Maratha Empire founded by Chhatrapati Shivaji Maharaj.
Manipur
Located in northeastern India bordering Myanmar, Manipur is a scenic valley surrounded by nine ranges of lush hills. Often called the "Jewel of India," it is home to Loktak Lake, the largest freshwater lake in the northeast, famous for its floating islands called phumdis. Manipur is the birthplace of modern polo, known locally as Sagol Kangjei, and is celebrated for its graceful classical Manipuri dance, handloom textiles, and powerhouse contribution to Indian sports.
Meghalaya
Translating to the "Abode of Clouds," Meghalaya is a hilly northeastern state renowned for receiving some of the highest rainfall on Earth, particularly in Mawsynram and Cherrapunji. Its misty plateaus feature dramatic waterfalls, limestone caves, and living root bridges painstakingly woven from rubber tree roots by the indigenous Khasi and Jaintia peoples. Meghalaya is also notable for its traditional matrilineal society, where lineage and property pass through the youngest daughter.
Mizoram
Located in the southernmost tip of northeast India, Mizoram is characterized by steep, rolling hills, bamboo forests, and high literacy rates. The Mizo people maintain a strong sense of community spirit known as Tlawmngaihna, emphasizing hospitality and selfless service. Agriculture, particularly horticulture and bamboo crafts, supports the rural economy, while the capital city of Aizawl perches dramatically along steep mountain ridges.
Nagaland
Bordering Myanmar in the far northeast, Nagaland is a mountainous state inhabited by sixteen major indigenous tribes, each with distinct dialects, attire, and warrior traditions. Known as the "Land of Festivals," Nagaland showcases its vibrant tribal heritage every December during the famous Hornbill Festival near Kohima. Agriculture and forestry form the backbone of daily life across its terraced hillsides and remote villages.
Odisha
Positioned along the eastern coast beside the Bay of Bengal, Odisha is steeped in ancient Kalinga history, classical Odissi dance, and monumental temple architecture. The Sun Temple at Konark, the Jagannath Temple in Puri, and the temples of Bhubaneswar form a renowned architectural triangle. Odisha also features Chilika Lake, Asia's largest brackish water lagoon, and possesses abundant mineral resources alongside a rapidly growing coastal industrial corridor.
Punjab
Situated in the fertile northwestern plains watered by the Sutlej, Beas, and Ravi rivers, Punjab—meaning "Land of Five Rivers"—is the agricultural heartland of India. It is the spiritual center of Sikhism, anchored by the Harmandir Sahib (Golden Temple) in Amritsar. Punjabi culture is celebrated worldwide for its energetic Bhangra music, warm hospitality, rich culinary traditions, and strong representation in India's armed forces.
Rajasthan
India's largest state by area, Rajasthan occupies the arid northwestern expanse of the Thar Desert and the ancient Aravalli Range. Known as the "Land of Kings," it is famous for majestic hilltop forts, opulent palaces, and vibrant cities like Jaipur, Udaipur, Jodhpur, and Jaisalmer. Colorful turbans, folk music, intricate block-printed textiles, and desert camel fairs define its royal Rajput heritage and thriving tourism economy.
Sikkim
Wedged between Nepal, Bhutan, and Tibet in the eastern Himalayas, Sikkim is India's least populous state and home to Kangchenjunga, the world's third-highest mountain peak. Sikkim became India's first fully organic farming state and is a global model for environmental conservation. Its culture blends Nepali, Lepcha, and Bhutia traditions, dotted with colorful Buddhist monasteries, alpine lakes, and rhododendron sanctuaries.
Tamil Nadu
Occupying the southeastern tip of the Indian peninsula, Tamil Nadu is a cradle of ancient Dravidian civilization and home to Tamil, one of the world's oldest living classical languages. The state is renowned for towering, intricately carved temple gopurams in cities like Madurai and Thanjavur, classical Bharatanatyam dance, and Carnatic music. Today, Tamil Nadu is also one of India's most urbanized and industrialized states, leading in automobile manufacturing, textiles, and electronics.
Telangana
Formed in 2014 as India's youngest state, Telangana sits on the central Deccan Plateau. Its capital, Hyderabad, is a dynamic blend of historic Nizami heritage—exemplified by the Charminar and Golconda Fort—and modern global technology, pharmaceuticals, and aerospace industries. Telangana is also known for its distinct Telugu dialect, Bathukamma floral festival, and the intricate silver filigree craft of Karimnagar.
Tripura
Surrounded on three sides by Bangladesh in northeastern India, Tripura is a land of lush green valleys, bamboo groves, and royal palaces. Once ruled by the Manikya dynasty, its capital Agartala houses the grand Ujjayanta Palace, while Unakoti features massive ancient rock-cut Shaivite reliefs carved into a forested hillside. Rubber plantations, natural gas, and intricate bamboo and cane handicrafts drive the local economy.
Uttar Pradesh
Located in the northern Gangetic plain, Uttar Pradesh is India's most populous state and a central stage for Indian history, politics, and spirituality. It is home to the iconic Taj Mahal in Agra, the ancient sacred city of Varanasi on the banks of the Ganges, and Ayodhya and Mathura. Agriculture dominates its fertile plains, while cities like Noida and Lucknow serve as major commercial, administrative, and cultural centers.
Uttarakhand
Carved from northern Uttar Pradesh in 2000, Uttarakhand—revered as "Devbhoomi" or "Land of the Gods"—spans the central Himalayas. It contains the sacred sources of India's holiest rivers, the Ganga at Gangotri and the Yamuna at Yamunotri, along with the Char Dham pilgrimage sites of Badrinath and Kedarnath. Beyond pilgrimage and yoga hubs like Rishikesh, the state boasts Jim Corbett National Park, India's oldest wildlife sanctuary.
West Bengal
Stretching from the Himalayan foothills of Darjeeling down to the mangrove forests of the Sundarbans on the Bay of Bengal, West Bengal possesses immense geographic and cultural diversity. Its capital, Kolkata, served as the capital of British India and sparked the Bengal Renaissance in literature, art, and cinema, producing luminaries like Rabindranath Tagore and Satyajit Ray. Durga Puja is the state's grandest cultural celebration, alongside world-famous Darjeeling tea and Bengali sweets.

The 8 Union Territories of India

Andaman and Nicobar Islands
Situated far out in the southeastern Bay of Bengal, this archipelago of over five hundred tropical islands features pristine white-sand beaches, coral reefs, and dense rainforests. Strategically located near international shipping lanes, the islands also hold historic significance due to the Cellular Jail in Port Blair, where Indian freedom fighters were imprisoned during colonial rule. Several isolated indigenous tribes continue to live protected lives across the outer islands.
Chandigarh
Serving uniquely as the joint capital of both Punjab and Haryana while remaining a federally administered Union Territory, Chandigarh is India's first planned modern city. Designed by Swiss-French architect Le Corbusier in the 1950s, it is famous for its geometric grid sectors, abundant green parks, Nek Chand's whimsical Rock Garden, and high standard of urban living.
Dadra and Nagar Haveli and Daman and Diu
Merged into a single Union Territory in 2020, these coastal and inland enclaves near Gujarat and Maharashtra share a history of Portuguese colonial administration until 1961. Daman and Diu offer tranquil Arabian Sea beaches, historic coastal forts, and Portuguese architecture, while Dadra and Nagar Haveli feature lush forested hills, tribal Warli culture, and thriving manufacturing industries.
Delhi (National Capital Territory of Delhi)
As the capital territory of India, Delhi is a sprawling metropolis that bridges centuries of imperial history with modern governance. Old Delhi showcases Mughal landmarks like the Red Fort and Jama Masjid alongside bustling spice markets, while New Delhi houses India's Parliament, Rashtrapati Bhavan, and diplomatic embassies. A magnet for commerce, education, and culture from across the nation, Delhi is famous for its street food, metro network, and layered monuments.
Jammu and Kashmir
Located in the northernmost region of India amid the Himalayas and Pir Panjal ranges, Jammu and Kashmir is celebrated globally for its breathtaking alpine valleys, glacial lakes, and saffron fields. The Kashmir Valley, centered around Srinagar and Dal Lake, is famed for houseboats, Mughal gardens, Pashmina shawls, and walnut wood carving, while the Jammu region is known as the "City of Temples," housing the revered Vaishno Devi shrine.
Ladakh
Separated from Jammu and Kashmir in 2019, Ladakh is a high-altitude cold desert nestled between the Karakoram and Great Himalayan mountain ranges. Known as the "Land of High Passes," it features dramatic barren landscapes, turquoise glacial lakes like Pangong Tso, and centuries-old Tibetan Buddhist monasteries perched on rocky cliffs. Leh and Kargil serve as its main hubs, attracting trekkers, motorcyclists, and stargazers from around the world.
Lakshadweep
India's smallest Union Territory, Lakshadweep is an archipelago of thirty-six coral atolls and islands scattered across the Laccadive Sea off the coast of Kerala. Only a handful of islands are inhabited, with Malayalam and Jeseri spoken by the local population. Surrounded by crystal-clear lagoons, vibrant coral reefs, and coconut palms, the islands rely on fishing, coir production, and tightly regulated eco-tourism.
Puducherry
Comprising four coastal enclaves—Puducherry, Karaikal, Yanam, and Mahe—scattered along the eastern and western coasts of southern India, this Union Territory retains a distinct French colonial charm from its history as a former French settlement until 1954. Its tree-lined White Town features mustard-yellow villas, French cafes, and seaside promenades, alongside the spiritual community of Auroville and the Sri Aurobindo Ashram.
"""
chunks = splitter.split_text(text)
print(len(chunks))
print(chunks[0])